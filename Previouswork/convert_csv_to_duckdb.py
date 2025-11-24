"""
CSV to DuckDB Conversion Script

One-time script to convert main CSV files to DuckDB database format.
This dramatically improves query performance (2-5 seconds vs 2-5 minutes).

USAGE:
    python convert_csv_to_duckdb.py

This will create:
- data/duckdb/transactions.duckdb (from ReferenceFiles/combined_transactions (1).csv)
- data/duckdb/users.duckdb (from ReferenceFiles/pase_integrada (3).csv)

Note: Pre-processed data (monthly_churn, churn_status, monthly_metrics) are handled
automatically by the dashboard with CSV fallbacks - no need to convert them to DuckDB.
"""

import duckdb
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple


DUCKDB_DIR = Path("data/duckdb")
DUCKDB_DIR.mkdir(parents=True, exist_ok=True)


def convert_csv_to_duckdb(
    csv_path: Path,
    db_path: Path,
    table_name: str = "data",
    chunk_size: int = 500000
) -> Tuple[bool, Optional[str]]:
    """
    Convert CSV file to DuckDB database format.
    
    Args:
        csv_path: Path to source CSV file
        db_path: Path to output DuckDB database file
        table_name: Name of the table in DuckDB
        chunk_size: Number of rows to process at a time (for large files)
        
    Returns:
        Tuple of (success, error_message)
    """
    try:
        if not csv_path.exists():
            return False, f"CSV file not found: {csv_path}"
        
        file_size_mb = csv_path.stat().st_size / (1024 * 1024)
        file_size_gb = file_size_mb / 1024
        
        print(f"\n[CONVERT] Converting {csv_path.name} ({file_size_gb:.2f}GB / {file_size_mb:.0f}MB)...")
        
        # Connect to DuckDB database
        conn = duckdb.connect(str(db_path))
        
        # Drop existing table if it exists
        conn.execute(f"DROP TABLE IF EXISTS {table_name}")
        
        # For large files (> 1GB), use chunking
        if file_size_mb > 1000:
            print(f"[CONVERT] Large file detected. Processing in chunks of {chunk_size:,} rows...")
            
            # Read chunks and insert into DuckDB
            chunk_count = 0
            total_rows = 0
            
            for chunk_df in pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False):
                chunk_count += 1
                
                # Convert fechaf to datetime if it exists
                if 'fechaf' in chunk_df.columns:
                    chunk_df['fechaf'] = pd.to_datetime(chunk_df['fechaf'], errors='coerce')
                
                # Create table from first chunk, insert for subsequent chunks
                if chunk_count == 1:
                    conn.execute(f"CREATE TABLE {table_name} AS SELECT * FROM chunk_df")
                else:
                    conn.execute(f"INSERT INTO {table_name} SELECT * FROM chunk_df")
                
                total_rows += len(chunk_df)
                
                if chunk_count % 10 == 0:
                    print(f"[CONVERT] Processed {chunk_count} chunks ({total_rows:,} rows)...")
            
            print(f"[CONVERT] Processed {chunk_count} chunks ({total_rows:,} total rows)")
        else:
            # For smaller files, load directly
            print(f"[CONVERT] Loading entire file...")
            df = pd.read_csv(csv_path, low_memory=False)
            
            # Convert fechaf to datetime if it exists
            if 'fechaf' in df.columns:
                df['fechaf'] = pd.to_datetime(df['fechaf'], errors='coerce')
            
            # Create table from DataFrame
            conn.execute(f"CREATE TABLE {table_name} AS SELECT * FROM df")
        
        # Get row count
        row_count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        
        # Create indexes for common filters
        try:
            if 'fechaf' in conn.execute(f"DESCRIBE {table_name}").fetchall():
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_fechaf ON {table_name}(fechaf)")
                print(f"[CONVERT] Created index on fechaf")
        except:
            pass  # Index creation might fail, but that's okay
        
        try:
            if 'state' in conn.execute(f"DESCRIBE {table_name}").fetchall():
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_state ON {table_name}(state)")
                print(f"[CONVERT] Created index on state")
        except:
            pass
        
        try:
            if 'id_user' in conn.execute(f"DESCRIBE {table_name}").fetchall():
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_id_user ON {table_name}(id_user)")
                print(f"[CONVERT] Created index on id_user")
        except:
            pass
        
        conn.close()
        
        db_size_mb = db_path.stat().st_size / (1024 * 1024)
        print(f"[SUCCESS] Converted to {db_path.name} ({db_size_mb:.1f}MB) with {row_count:,} rows")
        return True, None
        
    except Exception as e:
        return False, f"Error converting {csv_path.name}: {str(e)}"


def convert_all_databases() -> None:
    """Convert all required CSV files to DuckDB format."""
    print("=" * 60)
    print("CSV to DuckDB Conversion Script")
    print("=" * 60)
    
    conversions = [
        {
            "csv_path": Path("ReferenceFiles/combined_transactions (1).csv"),
            "db_path": DUCKDB_DIR / "transactions.duckdb",
            "table_name": "transactions"
        },
        {
            "csv_path": Path("ReferenceFiles/pase_integrada (3).csv"),
            "db_path": DUCKDB_DIR / "users.duckdb",
            "table_name": "users"
        }
    ]
    
    results = []
    
    for conv in conversions:
        csv_path = conv["csv_path"]
        
        success, error = convert_csv_to_duckdb(
            csv_path=csv_path,
            db_path=conv["db_path"],
            table_name=conv["table_name"]
        )
        
        results.append({
            "name": csv_path.name,
            "success": success,
            "error": error
        })
    
    # Summary
    print("\n" + "=" * 60)
    print("CONVERSION SUMMARY")
    print("=" * 60)
    
    successful = sum(1 for r in results if r["success"])
    failed = sum(1 for r in results if not r["success"])
    
    for result in results:
        if result["success"]:
            print(f"[OK] {result['name']}")
        else:
            print(f"[FAILED] {result['name']}: {result['error']}")
    
    print(f"\nSuccessful: {successful}")
    print(f"Failed: {failed}")
    print(f"\nDuckDB databases saved to: {DUCKDB_DIR}")
    
    if failed == 0:
        print("\n[SUCCESS] All conversions successful! You can now use dashboard4.py")
    else:
        print("\n[WARNING] Some conversions failed. Check errors above.")


if __name__ == "__main__":
    convert_all_databases()

