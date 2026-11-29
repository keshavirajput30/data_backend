import io
import json
import pandas as pd
from typing import Tuple, Dict, Any, List, Optional
from app.config import settings

ALLOWED_EXTENSIONS = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".jsonl", ".parquet"}

class FileValidationError(Exception):
    pass

def validate_file_size(file_bytes: bytes, max_mb: int = settings.MAX_UPLOAD_SIZE_MB):
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > max_mb:
        raise FileValidationError(f"File size ({size_mb:.2f} MB) exceeds maximum allowed size of {max_mb} MB.")
    if len(file_bytes) == 0:
        raise FileValidationError("The uploaded file is empty.")

def get_excel_sheets(file_bytes: bytes) -> List[str]:
    try:
        excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
        return excel_file.sheet_names
    except Exception as e:
        raise FileValidationError(f"Unable to read Excel workbook sheets: {str(e)}")

def parse_file_to_df(
    file_bytes: bytes,
    filename: str,
    options: Optional[Dict[str, Any]] = None
) -> Tuple[pd.DataFrame, str]:
    """
    Parses uploaded file bytes to a pandas DataFrame based on filename extension and options.
    Returns (DataFrame, file_format).
    """
    options = options or {}
    validate_file_size(file_bytes)
    
    ext = "." + filename.split(".")[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise FileValidationError(f"Unsupported file format '{ext}'. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}")

    try:
        if ext in [".csv", ".tsv", ".txt"]:
            delimiter = options.get("delimiter")
            if not delimiter:
                if ext == ".tsv":
                    delimiter = "\t"
                elif ext == ".txt":
                    delimiter = options.get("delimiter", ",")
                else:
                    delimiter = ","
            
            encoding = options.get("encoding", "utf-8")
            header = options.get("header_row", 0)
            skiprows = options.get("skip_rows", 0)
            decimal = options.get("decimal", ".")
            
            # Read first with fallback encoding if utf-8 fails
            try:
                df = pd.read_csv(
                    io.BytesIO(file_bytes),
                    sep=delimiter,
                    encoding=encoding,
                    header=header if header is not None else "infer",
                    skiprows=skiprows if skiprows else None,
                    decimal=decimal
                )
            except UnicodeDecodeError:
                df = pd.read_csv(
                    io.BytesIO(file_bytes),
                    sep=delimiter,
                    encoding="latin1",
                    header=header if header is not None else "infer",
                    skiprows=skiprows if skiprows else None,
                    decimal=decimal
                )
            file_format = "csv" if ext == ".csv" else ("tsv" if ext == ".tsv" else "txt")

        elif ext in [".xlsx", ".xls"]:
            sheet_name = options.get("sheet_name", 0)
            header = options.get("header_row", 0)
            skiprows = options.get("skip_rows", 0)
            
            df = pd.read_excel(
                io.BytesIO(file_bytes),
                sheet_name=sheet_name,
                header=header if header is not None else 0,
                skiprows=skiprows if skiprows else None
            )
            file_format = "excel"

        elif ext in [".json", ".jsonl"]:
            flatten = options.get("flatten_nested", True)
            content_str = file_bytes.decode("utf-8", errors="replace")
            
            if ext == ".jsonl" or options.get("is_jsonl", False):
                lines = [json.loads(line) for line in content_str.strip().split("\n") if line.strip()]
                if flatten:
                    df = pd.json_normalize(lines)
                else:
                    df = pd.DataFrame(lines)
                file_format = "jsonl"
            else:
                data = json.loads(content_str)
                if isinstance(data, list):
                    if flatten:
                        df = pd.json_normalize(data)
                    else:
                        df = pd.DataFrame(data)
                elif isinstance(data, dict):
                    # Check if there is an array inside
                    array_key = next((k for k, v in data.items() if isinstance(v, list)), None)
                    if array_key:
                        if flatten:
                            df = pd.json_normalize(data[array_key])
                        else:
                            df = pd.DataFrame(data[array_key])
                    else:
                        if flatten:
                            df = pd.json_normalize([data])
                        else:
                            df = pd.DataFrame([data])
                else:
                    raise FileValidationError("JSON content must be an array of objects or an object containing records.")
                file_format = "json"

        elif ext == ".parquet":
            df = pd.read_parquet(io.BytesIO(file_bytes))
            file_format = "parquet"

        else:
            raise FileValidationError(f"Unhandled file extension '{ext}'")

        if df.empty:
            raise FileValidationError("The parsed dataset contains no rows or columns.")

        # Ensure column names are strings and clean up whitespace
        df.columns = [str(c).strip() for c in df.columns]

        return df, file_format

    except FileValidationError:
        raise
    except Exception as e:
        raise FileValidationError(f"Failed to parse file: {str(e)}")
