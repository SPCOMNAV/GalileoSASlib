from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from utils.utils import (
    load_json_file,
    save_json_file,
    console_log,
    serialise_value,
    BASE_DIR,
    SCHEMA_DIR,
    CONFIG_DIR,
    DATA_DIR,
    RESULTS_DIR,
    GST_EPOCH,
    GST_WEEK_SECONDS,
    gst_to_recs_timestamp,
    generate_recs_filename,
    week_tow_to_gst_seconds,
)

# Import online RECS header parsing
from modules.Module_BGDandRECSdownloader import (
    parse_recs_header,
    RECSHeader,
    RECS_ONLINE_DIR,
)

################################################ CONSTANTS ################################################

RECS_DATA_DIR = DATA_DIR / "RECS_Unitary"

DEFAULT_OUTPUT_DIR = RESULTS_DIR / "RECS_parsed"

# Header sizes for different RECS formats
RECS_HEADER_SIZE_OLD = 16   # Old .RCS format
RECS_HEADER_SIZE_BIN = 25   # New online .bin format

# Full unitary RECS body size: 81920 chips = 10240 bytes
FULL_UNITARY_CHIPS = 81920
FULL_UNITARY_BYTES = FULL_UNITARY_CHIPS // 8  # 10240

# Deciseconds in a GST week (604800 seconds × 10)
WEEK_DECISECONDS = GST_WEEK_SECONDS * 10  # 6_048_000

# ── NChip lookup table (Galileo SAS Spec Table 9) ──────────────────────────────
# Maps the NChip code in the aggregated header to the chip count.
NCHIP_TABLE: Dict[int, int] = {
    0: 5_120,    # 1.001 ms
    1: 10_240,   # 2.002 ms
    2: 20_480,   # 4.004 ms
    3: 40_960,   # 8.008 ms
    4: 81_920,   # 16.006 ms (full unitary RECS)
}

################################################ ERRORS ################################################

class ParseError(RuntimeError):
    """Error during parsing operations."""
    pass

################################################# Schema / Config loaders #################################################

def load_schema() -> Dict[str, Any]:
    """Load the block schema from JSON."""
    return load_json_file(SCHEMA_DIR / "BGDandRECSparser_schema.json")


def load_config() -> Dict[str, Any]:
    """Load current config values."""
    return load_json_file(CONFIG_DIR / "BGDandRECSparser.json")


def save_config(config: Dict[str, Any]) -> None:
    """Persist config values."""
    save_json_file(CONFIG_DIR / "BGDandRECSparser.json", config)


################################################# Helper functions #################################################

def _debug(msg: str) -> None:
    """Print debug message with block name prefix.
    
    Args:
        msg: Debug message to print.
    """
    console_log("BGDandRECSParser", msg)


def _iter_recs_files(candidates: Optional[object]) -> List[Path]:
    """Resolve RECS file paths from various input formats.
    
    Only processes explicitly provided files - no automatic directory scanning.
    This ensures only RECS files from ExecutionContext (downloader) are processed.
    
    Args:
        candidates: Input specification (path string, Path object, or list of paths).
                   None or empty list returns empty list (no files to process).
    
    Returns:
        List of resolved absolute Path objects.
    
    Raises:
        TypeError: If candidates type is not supported.
        ParseError: If any specified file is missing.
    """
    # No automatic scanning - only process explicitly provided files
    if candidates is None:
        return []
    
    resolved = []
    if isinstance(candidates, (str, Path)):
        resolved = [Path(candidates)]
    elif isinstance(candidates, Sequence) and not isinstance(candidates, str):
        for item in candidates:
            resolved.append(Path(item))
    else:
        raise TypeError("Unsupported RECS file specification")

    if not resolved:
        return []

    unique_paths = []
    seen = set()
    for path in resolved:
        if path.is_absolute():
            absolute = path.resolve()
        else:
            candidate = (RECS_DATA_DIR / path).resolve()
            if not candidate.exists():
                candidate = (BASE_DIR / path).resolve()
            absolute = candidate
        
        if absolute not in seen:
            if not absolute.exists():
                raise ParseError(f"Missing RECS file: {absolute}")
            seen.add(absolute)
            unique_paths.append(absolute)

    return unique_paths


############################################## NChip HELPERS ##############################################

def nchip_to_chips(nchip_code: int) -> int:
    """Look up the chip count for a given NChip code (Galileo SAS Spec Table 9).

    Args:
        nchip_code: NChip value from the aggregated RECS header (0–4).

    Returns:
        Number of chips per unitary RECS.

    Raises:
        ParseError: If the code is reserved / unknown.
    """
    if nchip_code not in NCHIP_TABLE:
        raise ParseError(
            f"Unknown NChip code {nchip_code}. "
            f"Valid codes: {sorted(NCHIP_TABLE.keys())}"
        )
    return NCHIP_TABLE[nchip_code]


def nchip_to_bytes(nchip_code: int) -> int:
    """Return the byte length of one unitary RECS body for *nchip_code*."""
    return nchip_to_chips(nchip_code) // 8


############################################## HEADER BUILDERS ##############################################

def build_unitary_header(
    provider: str,
    intv: int,
    wn: int,
    atow_decisec: int,
    svid: int,
    kdi: int,
    rand_flag: int,
    file_version: int,
) -> bytes:
    """Build a 16-byte unitary RECS header (.RCS format).

    Bit layout (128 bits = 16 bytes, big-endian):
        Provider    32 bits  (4 ASCII chars)
        IntV         8 bits
        Reserved     4 bits  (set to 0)
        WN          12 bits  (mod 4096)
        ATOW        24 bits  (deciseconds within the week)
        SVID         8 bits
        KDI          8 bits
        RAND         8 bits
        FileVersion  8 bits
        HeaderLength 16 bits (0x0010 = 16)

    Args:
        provider: 4-char ASCII provider string.
        intv: Interface version.
        wn: GST week number (will be taken mod 4096 for 12-bit field).
        atow_decisec: Adapted Time-of-Week in deciseconds.
        svid: Satellite vehicle ID.
        kdi: Key Delay Indicator.
        rand_flag: Randomisation flag.
        file_version: File format version.

    Returns:
        16-byte header as *bytes*.
    """
    # Provider — exactly 4 ASCII bytes
    prov_bytes = provider[:4].ljust(4).encode("ascii")

    # WN fits in 12 bits → mod 4096
    wn12 = wn % 4096

    # Reserved (4 bits) + WN high nibble
    reserved = 0
    byte5 = ((reserved & 0x0F) << 4) | ((wn12 >> 8) & 0x0F)
    byte6 = wn12 & 0xFF

    # ATOW: 24-bit big-endian
    atow_bytes = atow_decisec.to_bytes(3, "big")

    # HeaderLength = 16 (0x0010)
    header_len = struct.pack(">H", 0x0010)

    hdr = bytearray(16)
    hdr[0:4] = prov_bytes
    hdr[4] = intv & 0xFF
    hdr[5] = byte5
    hdr[6] = byte6
    hdr[7:10] = atow_bytes
    hdr[10] = svid & 0xFF
    hdr[11] = kdi & 0xFF
    hdr[12] = rand_flag & 0xFF
    hdr[13] = file_version & 0xFF
    hdr[14:16] = header_len

    return bytes(hdr)


############################################## BGD FILE PARSING ##############################################

# ── BGD file format (ACAS spec v1.2, validated against real GSCX files) ────────
#
# The .BGD file carries per-satellite BGD(E1,E6) values: the satellite hardware
# group delay between the E1 and E6 signal paths, a deterministic bias that must
# be corrected BEFORE the Galileo SAS authentication test (Eq. 14, TAES 2023).
# Since jul-2026 the SAS server bundles it inside the RECS TAR.
#
# File structure:
#   Bytes  0- 3: Provider       (4 ASCII chars, e.g. "GSCX")
#   Byte      4: IntV           (Interface Version)
#   Bytes  5-12: Timing fields  (validity start/period; not needed here)
#   Bytes 13-17: BVI (4 bits) + satellite mask (36 bits, MSB = SVID 1)
#   Bytes 18-72: Reserved/filler
#   Bytes 73-74: HeaderLength   (uint16 big-endian, = 75)
#   Bytes 75+  : BGD data       — COMPACT: one int16 big-endian per SVID *in the
#                mask*, scale 0.02 m. The body may contain several consecutive
#                blocks of len(mask) values (validity sub-periods); files seen
#                so far repeat the same block.
#
# int16 encoding — both variants exist in the wild, so it is auto-detected:
#   * two's complement  (server files since jul-2026: values hug 0x0000)
#   * offset-binary     (2024 files: values hug 0x8000; m = (u16 − 32768)·0.02)
# ─────────────────────────────────────────────────────────────────────────

BGD_HEADER_SIZE = 75            # Fallback when the HeaderLength field is absurd
BGD_HEADER_LEN_OFFSET = 73      # uint16 BE HeaderLength field
BGD_MASK_OFFSET = 13            # BVI nibble + 36-bit SVID mask
BGD_SCALE_M = 0.02              # Meters per LSB
BGD_MASK_BITS = 36              # SVIDs 1..36

BGDValue = NamedTuple("BGDValue", [
    ("svid", int),
    ("raw", int),
    ("meters", float),
])


def parse_bgd_file(source: Path) -> Dict[str, Any]:
    """Parse a Galileo SAS .BGD file to extract per-satellite BGD(E1,E6) values.

    Args:
        source: Path to the .BGD file.

    Returns:
        Dict with keys:
            - ``source_path``: Original file path.
            - ``provider``: 4-char provider string (e.g. "GSCX").
            - ``interface_version``: IntV byte.
            - ``bvi``: BGD Validity Indicator nibble.
            - ``header_length``: Header length actually used (bytes).
            - ``satellite_mask``: List of SVIDs present in the mask.
            - ``encoding``: "twos_complement" or "offset_binary" (auto-detected).
            - ``n_blocks``: Number of value blocks found in the body.
            - ``blocks_identical``: True when every block repeats the first one.
            - ``bgd_meters``: Dict mapping SVID (int) → BGD(E1,E6) in meters,
                              taken from the first block.

    Raises:
        ParseError: If the file is too small or has an invalid format.
    """
    _debug(f"Parsing BGD file: {source.name}")

    raw = source.read_bytes()
    if len(raw) < BGD_HEADER_SIZE + 2:
        raise ParseError(
            f"BGD file too small: {len(raw)} bytes (need ≥{BGD_HEADER_SIZE + 2})"
        )

    # ── Header ──────────────────────────────────────────────────────────
    provider = raw[0:4].decode("ascii", errors="replace")
    intv = raw[4]
    header_length = struct.unpack_from(">H", raw, BGD_HEADER_LEN_OFFSET)[0]
    if not (BGD_MASK_OFFSET + 5 <= header_length <= len(raw) - 2):
        _debug(f"  Implausible HeaderLength={header_length}, "
               f"falling back to {BGD_HEADER_SIZE}")
        header_length = BGD_HEADER_SIZE

    # ── Satellite mask: BVI (4 bits) + 36 bits, MSB = SVID 1 ────────────
    bvi = raw[BGD_MASK_OFFSET] >> 4
    bitstream = ((raw[BGD_MASK_OFFSET] & 0x0F) << 32) | int.from_bytes(
        raw[BGD_MASK_OFFSET + 1:BGD_MASK_OFFSET + 5], "big")
    svids_in_mask: List[int] = [
        i + 1 for i in range(BGD_MASK_BITS)
        if (bitstream >> (BGD_MASK_BITS - 1 - i)) & 1
    ]
    if not svids_in_mask:
        raise ParseError("BGD satellite mask is empty")

    _debug(f"  Provider={provider}, IntV={intv}, BVI={bvi}, "
           f"SVIDs in mask ({len(svids_in_mask)}): {svids_in_mask}")

    # ── Body: N blocks of one int16 BE per masked SVID ──────────────────
    body = raw[header_length:]
    block_bytes = 2 * len(svids_in_mask)
    n_blocks = len(body) // block_bytes
    if n_blocks == 0:
        raise ParseError(
            f"BGD body too small: {len(body)} bytes for "
            f"{len(svids_in_mask)} masked SVIDs (need {block_bytes})"
        )
    if len(body) % block_bytes:
        _debug(f"  Warning: {len(body) % block_bytes} trailing byte(s) ignored")

    # Encoding auto-detection: decode both ways and keep the physically
    # plausible one. BGDs are metre-level, and the wrong decoding lands near
    # ±655 m because each variant's raw values hug the opposite end of the
    # uint16 range (offset-binary ≈ 0x8000, two's complement ≈ 0x0000).
    u16_all = [struct.unpack_from(">H", body, i * 2)[0]
               for i in range(n_blocks * len(svids_in_mask))]
    _mean_ob = sum(abs(u - 32768) for u in u16_all) / len(u16_all)
    _mean_tc = sum(abs(u - 65536 if u >= 32768 else u) for u in u16_all) / len(u16_all)
    offset_binary = _mean_ob < _mean_tc
    encoding = "offset_binary" if offset_binary else "twos_complement"

    blocks: List[Dict[int, float]] = []
    for b in range(n_blocks):
        block: Dict[int, float] = {}
        for i, svid in enumerate(svids_in_mask):
            u16 = u16_all[b * len(svids_in_mask) + i]
            if offset_binary:
                raw_val = u16 - 32768
            else:
                raw_val = u16 - 65536 if u16 >= 32768 else u16
            block[svid] = raw_val * BGD_SCALE_M
        blocks.append(block)

    blocks_identical = all(b == blocks[0] for b in blocks[1:])
    bgd_meters = blocks[0]

    _debug(f"  Encoding={encoding}, {n_blocks} block(s)"
           + ("" if blocks_identical else " (blocks DIFFER — using the first)"))
    for svid, bgd_m in bgd_meters.items():
        _debug(f"  SVID {svid:2d}: BGD(E1,E6) = {bgd_m:+6.2f} m")

    return {
        "source_path": str(source),
        "provider": provider,
        "interface_version": intv,
        "bvi": bvi,
        "header_length": header_length,
        "satellite_mask": svids_in_mask,
        "encoding": encoding,
        "n_blocks": n_blocks,
        "blocks_identical": blocks_identical,
        "bgd_meters": bgd_meters,
    }


############################################## CORE PARSING ##############################################

def detect_recs_format(source: Path) -> Tuple[str, int]:
    """Detect RECS file format based on extension and content.

    Args:
        source: Path to the RECS file.

    Returns:
        Tuple of (format_name, header_size) where format_name is 'old' or 'bin'.
    """
    ext = source.suffix.lower()
    if ext == ".bin":
        return ("bin", RECS_HEADER_SIZE_BIN)
    elif ext in (".rcs", ".recs"):
        return ("old", RECS_HEADER_SIZE_OLD)
    else:
        return ("old", RECS_HEADER_SIZE_OLD)


def parse_aggregated_recs(
    source: Path,
    *,
    output_directory: Optional[Path] = None,
    zero_pad_to_full: bool = True,
) -> Dict[str, Any]:
    """Parse an aggregated RECS *.bin* file into individual unitary *.RCS* files.

    Processing steps:
        1. Read and parse the 25-byte aggregated header.
        2. Look up the per-RECS chip count via NChip (Table 9).
        3. Split the concatenated body into individual RECS records.
        4. For each record, compute the GST timestamp (ATOW + i × RTBA).
        5. Build a 16-byte unitary header and save as ``XXXXII_YYDDDHHMMSSS_ss_K_R_VV.RCS``.

    If *zero_pad_to_full* is True and NChip < 81920, each unitary body
    is right-padded with zero bytes to the full 10 240 bytes (81 920 chips)
    so that downstream blocks always receive fixed-size RECS bodies.

    Args:
        source: Path to the aggregated ``.bin`` file.
        output_directory: Where to write the unitary files.
                          Defaults to ``source.parent``.
        zero_pad_to_full: Pad each unitary body to 10 240 bytes.

    Returns:
        Dict with keys:
            - ``source_path``: Original aggregated file path.
            - ``header``: Parsed aggregated header (dict).
            - ``n_recs``: Number of unitary RECS extracted.
            - ``nchip_code``: NChip index from header.
            - ``chips_per_recs``: Chip count per RECS.
            - ``bytes_per_recs_raw``: Raw byte count per RECS (before padding).
            - ``unitary_files``: List of dicts, each with ``path``, ``gst_seconds``,
              ``atow_decisec``, ``wn``, ``svid``, ``index``.

    Raises:
        ParseError: On malformed data or remaining bytes after splitting.
    """
    _debug(f"Parsing aggregated RECS file: {source.name}")

    raw = source.read_bytes()
    if len(raw) < RECS_HEADER_SIZE_BIN:
        raise ParseError(
            f"File too small for aggregated header: {len(raw)} bytes "
            f"(need {RECS_HEADER_SIZE_BIN})"
        )

    # ── 1. Parse header ─────────────────────────────────────────────────
    header = parse_recs_header(raw)
    if header is None:
        raise ParseError(f"Failed to parse header of {source.name}")

    _debug(
        f"  Header: Provider={header.provider}, SVID={header.svid}, "
        f"WN={header.wn}, ATOW={header.atow} dsec, "
        f"Duration={header.duration} dsec, NChip={header.nchip}, "
        f"RTBA={header.rtba} dsec, KDI={header.kdi}, RAND={header.rand}"
    )

    # ── 2. Determine per-RECS size ──────────────────────────────────────
    chips = nchip_to_chips(header.nchip)
    bytes_per_recs = chips // 8

    payload = raw[RECS_HEADER_SIZE_BIN:]
    if len(payload) == 0:
        raise ParseError("Aggregated RECS file has no payload data")

    if len(payload) % bytes_per_recs != 0:
        # Fallback: try with full 81920 chips (server may ignore nchip)
        if len(payload) % FULL_UNITARY_BYTES == 0:
            _debug(
                f"  Payload not divisible by {bytes_per_recs} bytes "
                f"(nchip={header.nchip}). Using full {FULL_UNITARY_BYTES} bytes."
            )
            chips = FULL_UNITARY_CHIPS
            bytes_per_recs = FULL_UNITARY_BYTES
        else:
            raise ParseError(
                f"Payload {len(payload)} bytes is not a multiple of "
                f"per-RECS size {bytes_per_recs} bytes (nchip={header.nchip})"
            )

    n_recs = len(payload) // bytes_per_recs
    _debug(
        f"  Payload: {len(payload)} bytes, {chips} chips/RECS, "
        f"{bytes_per_recs} bytes/RECS → {n_recs} unitary RECS"
    )

    # ── 3. Resolve output directory ─────────────────────────────────────
    out_dir = output_directory or source.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 4. Split & save individual RECS ─────────────────────────────────
    # Provider for filenames: first 4 chars of aggregated provider
    provider4 = header.provider[:4].ljust(4)
    intv_str = f"{header.interface_version:02d}"

    unitary_files: List[Dict[str, Any]] = []

    for idx in range(n_recs):
        # Extract the raw body for this RECS
        start = idx * bytes_per_recs
        end = start + bytes_per_recs
        body = payload[start:end]

        # Zero-pad to full size if requested and needed
        if zero_pad_to_full and len(body) < FULL_UNITARY_BYTES:
            body = body + b"\x00" * (FULL_UNITARY_BYTES - len(body))

        # Compute timing for this RECS
        recs_atow_decisec = header.atow + idx * header.rtba

        # Handle week rollover
        recs_wn = header.wn
        while recs_atow_decisec >= WEEK_DECISECONDS:
            recs_atow_decisec -= WEEK_DECISECONDS
            recs_wn += 1

        # Convert to GST seconds for filename generation
        recs_gst_sec = week_tow_to_gst_seconds(recs_wn, recs_atow_decisec / 10.0)

        # Generate filename
        recs_filename = generate_recs_filename(
            gst_sec=recs_gst_sec,
            svid=header.svid,
            kdi=header.kdi,
            provider=provider4,
            interface_version=intv_str,
            rand=header.rand,
            file_version=header.file_version,
        )

        # Build 16-byte unitary header
        unitary_hdr = build_unitary_header(
            provider=provider4,
            intv=header.interface_version,
            wn=recs_wn,
            atow_decisec=recs_atow_decisec,
            svid=header.svid,
            kdi=header.kdi,
            rand_flag=header.rand,
            file_version=header.file_version,
        )

        # Write unitary file
        out_path = out_dir / recs_filename
        out_path.write_bytes(unitary_hdr + body)

        _debug(
            f"  [{idx + 1}/{n_recs}] {recs_filename}  "
            f"(WN={recs_wn}, ATOW={recs_atow_decisec} dsec, "
            f"body={len(body)} bytes)"
        )

        unitary_files.append({
            "path": str(out_path),
            "filename": recs_filename,
            "index": idx,
            "svid": header.svid,
            "wn": recs_wn,
            "atow_decisec": recs_atow_decisec,
            "gst_seconds": recs_gst_sec,
            "body_bytes": len(body),
        })

    return {
        "source_path": str(source),
        "header": header._asdict(),
        "n_recs": n_recs,
        "nchip_code": header.nchip,
        "chips_per_recs": chips,
        "bytes_per_recs_raw": bytes_per_recs,
        "unitary_files": unitary_files,
    }


def parse_recs_file_to_binary(
    source: Path,
    *,
    output_directory: Optional[Path] = None,
    force_format: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse a RECS file and extract binaries.

    For aggregated ``.bin`` files this delegates to :func:`parse_aggregated_recs`
    which splits the concatenated payload into individual unitary ``.RCS`` files.

    For old ``.RCS`` files, the 16-byte header is stripped and the raw payload
    is saved as a ``.bin`` file (legacy behaviour).

    Args:
        source: Path to the RECS file.
        output_directory: Directory to save output. Uses source directory if None.
        force_format: Force a specific format ('old' or 'bin'). Auto-detects if None.

    Returns:
        Dict with parsing results.
    """
    _debug(f"Parsing RECS file: {source}")

    if force_format:
        format_name = force_format
    else:
        format_name, _ = detect_recs_format(source)

    # ── Aggregated .bin → split into unitary .RCS ──
    if format_name == "bin":
        return parse_aggregated_recs(
            source, output_directory=output_directory
        )

    # ── Legacy .RCS → strip header, save payload ──
    raw_bytes = source.read_bytes()
    header_size = RECS_HEADER_SIZE_OLD
    _debug(f"  Format: old (unitary), Header size: {header_size} bytes")

    if len(raw_bytes) < header_size:
        raise ParseError(
            f"RECS file '{source}' is too small for header "
            f"({len(raw_bytes)} < {header_size})"
        )

    payload = raw_bytes[header_size:]

    target_dir = (output_directory or source.parent)
    target_dir.mkdir(parents=True, exist_ok=True)
    binary_payload_path = target_dir / f"{source.stem}.bin"

    _debug(f"  Exporting raw binary payload to: {binary_payload_path}")
    binary_payload_path.write_bytes(payload)

    return {
        "source_path": str(source),
        "format": "old",
        "header_size": header_size,
        "total_size": len(raw_bytes),
        "payload_size": len(payload),
        "binary_payload_path": str(binary_payload_path),
        # Legacy files produce a single unitary file (themselves)
        "unitary_files": [
            {
                "path": str(source),
                "filename": source.name,
                "index": 0,
                "body_bytes": len(payload),
            }
        ],
    }


def parse_online_recs_file(
    source: Path,
    *,
    output_directory: Optional[Path] = None,
) -> Dict[str, Any]:
    """Parse an online RECS .bin file (25-byte header) into unitary .RCS files.

    Convenience wrapper around :func:`parse_recs_file_to_binary` with
    ``force_format='bin'``.
    """
    return parse_recs_file_to_binary(
        source, output_directory=output_directory, force_format="bin"
    )


############################################### PIPELINE EXECUTION ##############################################

def _run_pipeline_legacy(
    config: Optional[Mapping[str, object]] = None,
    *,
    recs_enabled: bool = True,
    bgd_enabled: bool = True,
    recs_files: Optional[List[str]] = None,
    bgd_files: Optional[List[str]] = None,
    logger=None,
    **kwargs,
) -> Dict[str, Any]:
    """Run the parser pipeline.

    For each aggregated ``.bin`` file the parser:
      1. Reads the 25-byte header.
      2. Splits the body into N individual RECS based on NChip (Table 9).
      3. Writes each as a unitary ``.RCS`` file with a 16-byte header and
         proper ``XXXXII_YYDDDHHMMSSS_ss_K_R_VV.RCS`` naming.
      4. Stores the resulting file list in :class:`ExecutionContext` so the
         decryption block can pick them up.

    Legacy ``.RCS`` files are passed through unchanged (only header-stripped
    payloads are written).

    Args:
        config: Optional configuration mapping to override JSON config.
        recs_enabled: Whether RECS parsing is enabled (from SASpipeline).
        bgd_enabled: Whether BGD parsing is enabled (from SASpipeline).
        recs_files: List of RECS file paths (from SASpipeline via ExecutionContext).
        logger: Optional callback for GUI-visible logging.

    Returns:
        Dictionary with parsing results.
    """
    def _log(msg: str) -> None:
        """Log to both console and GUI (if logger provided)."""
        _debug(msg)
        if logger:
            logger(msg)

    # Load config from own JSON, then apply overrides
    base_config = load_config()
    if config:
        base_config.update(config)
    config_map = base_config

    # Get RECS files from parameter or config (only if enabled)
    recs_candidates = None
    if recs_enabled:
        recs_candidates = recs_files or config_map.get("recs_files")
        if recs_candidates:
            _log(f"Processing {len(recs_candidates)} aggregated RECS file(s)")
        else:
            _log("No RECS files to parse")
    else:
        _log("RECS parsing disabled")

    output_directory = config_map.get("output_directory")

    # Resolve output directory — prefer execution-specific location
    output_dir_path = None
    if output_directory:
        output_dir_candidate = Path(str(output_directory)).expanduser()
        if not output_dir_candidate.is_absolute():
            output_dir_candidate = (BASE_DIR / output_dir_candidate).resolve()
        output_dir_path = output_dir_candidate
    else:
        from utils.execution_context import get_execution_context
        ctx = get_execution_context()
        if ctx.get_execution_id():
            output_dir_path = ctx.get_execution_results_dir("RECS_parsed")
        else:
            output_dir_path = DEFAULT_OUTPUT_DIR

    if output_dir_path:
        output_dir_path.mkdir(parents=True, exist_ok=True)

    # ── Parse RECS files ────────────────────────────────────────────────
    recs_results: List[Dict[str, Any]] = []
    all_unitary_paths: List[str] = []

    if recs_enabled and recs_candidates:
        recs_paths = _iter_recs_files(recs_candidates)
        for recs_path in recs_paths:
            try:
                _log(f"Parsing: {recs_path.name}")
                result = parse_recs_file_to_binary(
                    recs_path,
                    output_directory=output_dir_path,
                )
                recs_results.append(result)

                # Collect unitary file paths for downstream blocks
                n_unitary = 0
                for uf in result.get("unitary_files", []):
                    path = uf.get("path")
                    if path:
                        all_unitary_paths.append(path)
                        n_unitary += 1

                nchip_code = result.get("nchip_code", "?")
                chips = result.get("chips_per_recs", "?")
                _log(
                    f"  → {n_unitary} unitary RECS "
                    f"(NChip={nchip_code}, {chips} chips/RECS)"
                )

            except Exception as exc:
                _log(f"ERROR parsing '{recs_path.name}': {exc}")
                raise ParseError(
                    f"Failed to parse RECS file '{recs_path}': {exc}"
                ) from exc

    # Store parsed unitary files in ExecutionContext for downstream blocks
    if all_unitary_paths:
        from utils.execution_context import get_execution_context
        ctx = get_execution_context()
        ctx.set("parsed_recs_files", all_unitary_paths)

    # ── BGD parsing ─────────────────────────────────────────────────────
    # BGD files arrive from the downloader (bundled in the RECS TAR) or from
    # this block's own config; parse whatever is available — the per-SVID
    # BGD(E1,E6) map feeds the deterministic correction in the authenticator.
    bgd_candidates = list(bgd_files or config_map.get("bgd_files") or [])
    bgd_results: List[Dict[str, Any]] = []
    bgd_meters_all: Dict[int, float] = {}

    for item in bgd_candidates:
        path = Path(str(item))
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        if not path.exists():
            _log(f"BGD file not found, skipping: {path}")
            continue
        try:
            parsed = parse_bgd_file(path)
        except (ParseError, OSError) as exc:
            # A bad BGD file must not kill the run — the authenticator
            # falls back to the scalar bgd_e1_e6_m correction.
            _log(f"ERROR parsing BGD '{path.name}': {exc}")
            continue
        bgd_results.append(parsed)
        bgd_meters_all.update(parsed.get("bgd_meters") or {})

    if bgd_candidates:
        _log(f"BGD: {len(bgd_results)}/{len(bgd_candidates)} file(s) parsed → "
             f"{len(bgd_meters_all)} SVID(s) with BGD(E1,E6)")

    total_unitary = sum(r.get("n_recs", 1) for r in recs_results)
    _log(
        f"Done: {len(recs_results)} aggregated → "
        f"{total_unitary} unitary RECS file(s)"
    )

    return {
        "recs": recs_results,
        "parsed_recs_files": all_unitary_paths,
        "bgd": bgd_results,
        "bgd_parsed_files": [r["source_path"] for r in bgd_results],
        "bgd_meters": bgd_meters_all,
        "output_directory": str(output_dir_path) if output_dir_path else None,
    }


def run_pipeline(
    config: Optional[Mapping[str, object]] = None,
    inputs: Optional[Mapping[str, Any]] = None,
    globals: Optional[Mapping[str, Any]] = None,
    logger=print,
) -> Dict[str, Any]:
    """Schema-driven entry point.
    consumes: recs_files, bgd_files (svid_encrypted comes from globals)
    produces: parsed_recs_files, bgd_meters
    """
    inputs = dict(inputs or {})
    g = dict(globals or {})
    svid_encrypted = (g.get("svid_encrypted") or "").strip()
    raw = _run_pipeline_legacy(
        config=config,
        recs_enabled=bool(svid_encrypted),
        recs_files=inputs.get("recs_files"),
        bgd_files=inputs.get("bgd_files"),
        logger=logger,
    )
    return {
        "outputs": {
            "parsed_recs_files": list(raw.get("parsed_recs_files") or []),
            "bgd_meters": dict(raw.get("bgd_meters") or {}),
        },
        "summary": {
            "aggregated_count": len(raw.get("recs", [])),
            "unitary_count": len(raw.get("parsed_recs_files") or []),
            "bgd_count": len(raw.get("bgd_parsed_files") or []),
            "bgd_svids": len(raw.get("bgd_meters") or {}),
        },
        "data": raw,
    }


run_pipeline.__contract_version__ = "1.0"


def run_pipeline_from_json(payload: Union[str, Mapping[str, object]]) -> Dict[str, Any]:
    """Execute the parser pipeline from a JSON-compatible payload."""
    if isinstance(payload, str):
        try:
            config_map = json.loads(payload.strip() or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON payload for parser pipeline") from exc
    elif isinstance(payload, Mapping):
        config_map = payload
    else:
        raise TypeError("Parser payload must be a mapping or JSON string")

    result = run_pipeline(config_map)
    return serialise_value(result)


################################################ EXPORTS ##############################################

__all__ = [
    "load_schema",
    "load_config",
    "save_config",
    "run_pipeline",
    "run_pipeline_from_json",
    "parse_bgd_file",
    "parse_recs_file_to_binary",
    "parse_aggregated_recs",
    "parse_online_recs_file",
    "detect_recs_format",
    "build_unitary_header",
    "nchip_to_chips",
    "nchip_to_bytes",
    "ParseError",
    "NCHIP_TABLE",
    "RECS_HEADER_SIZE_OLD",
    "RECS_HEADER_SIZE_BIN",
    "FULL_UNITARY_CHIPS",
    "FULL_UNITARY_BYTES",
]
