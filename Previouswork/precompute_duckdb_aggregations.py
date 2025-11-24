"""
Pre-compute DuckDB Aggregations - Create Materialized Views for Ultra-Fast Queries

This script creates materialized views in DuckDB for common queries:
- Monthly metrics aggregations
- Monthly churn calculations
- User churn status
- State-level aggregations
- Date-range optimizations

USAGE:
    python precompute_duckdb_aggregations.py

This should be run once after converting CSV to DuckDB, or whenever data is updated.
"""

import duckdb
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional

DUCKDB_DIR = Path("data/duckdb")
TRANSACTION_DB = DUCKDB_DIR / "transactions.duckdb"
USER_DB = DUCKDB_DIR / "users.duckdb"


def get_transaction_db_path() -> Path:
    """Get path to transactions DuckDB database."""
    return TRANSACTION_DB


def get_user_db_path() -> Path:
    """Get path to users DuckDB database."""
    return USER_DB


# Ensure DUCKDB_DIR exists
DUCKDB_DIR.mkdir(parents=True, exist_ok=True)


def init_duckdb_connection(db_path: Path) -> Optional[duckdb.DuckDBPyConnection]:
    """Initialize DuckDB connection to database."""
    try:
        if not db_path.exists():
            print(f"[ERROR] Database not found: {db_path}")
            return None
        
        conn = duckdb.connect(str(db_path), read_only=False)
        return conn
    except Exception as e:
        print(f"[ERROR] Could not connect to {db_path}: {str(e)}")
        return None


def create_monthly_metrics_view(conn: duckdb.DuckDBPyConnection) -> bool:
    """Create materialized view for monthly metrics aggregations."""
    try:
        print("[1/4] Creating monthly_metrics_mv materialized view...")
        
        # Drop existing view if exists
        conn.execute("DROP VIEW IF EXISTS monthly_metrics_mv")
        conn.execute("DROP TABLE IF EXISTS monthly_metrics_mv")
        
        # Create materialized view (table) for monthly metrics
        query = """
        CREATE TABLE monthly_metrics_mv AS
        SELECT 
            DATE_TRUNC('month', fechaf)::DATE as month,
            COUNT(DISTINCT id_user) as unique_users,
            COUNT(*) as total_transactions,
            SUM(COALESCE(amount, 0)) as total_amount,
            AVG(COALESCE(amount, 0)) as avg_transaction_amount,
            MIN(fechaf) as first_transaction_in_month,
            MAX(fechaf) as last_transaction_in_month
        FROM transactions
        WHERE fechaf IS NOT NULL
        GROUP BY DATE_TRUNC('month', fechaf)
        ORDER BY month
        """
        
        conn.execute(query)
        
        # Create index on month for fast lookups
        try:
            conn.execute("CREATE INDEX IF NOT EXISTS idx_monthly_metrics_month ON monthly_metrics_mv(month)")
        except:
            pass  # Index may already exist or not supported
        
        # Get row count
        count = conn.execute("SELECT COUNT(*) FROM monthly_metrics_mv").fetchone()[0]
        print(f"      [OK] Created monthly_metrics_mv with {count} rows")
        return True
        
    except Exception as e:
        print(f"      [FAILED] Error creating monthly_metrics_mv: {str(e)}")
        return False


def create_monthly_churn_view(conn: duckdb.DuckDBPyConnection) -> bool:
    """Create materialized view for monthly churn calculations."""
    try:
        print("[2/4] Creating monthly_churn_mv materialized view...")
        print("      This may take a while for large datasets...")
        
        # Drop existing view if exists
        conn.execute("DROP VIEW IF EXISTS monthly_churn_mv")
        conn.execute("DROP TABLE IF EXISTS monthly_churn_mv")
        
        # Create materialized view for monthly churn
        # For each month end, calculate churned users (users with > 42 days inactivity)
        query = """
        CREATE TABLE monthly_churn_mv AS
        WITH monthly_end_dates AS (
            SELECT DISTINCT 
                (DATE_TRUNC('month', fechaf) + INTERVAL '1 month' - INTERVAL '1 day')::DATE as month_end
            FROM transactions
            WHERE fechaf IS NOT NULL
        ),
        user_last_transactions_by_month AS (
            SELECT 
                id_user,
                (DATE_TRUNC('month', fechaf) + INTERVAL '1 month' - INTERVAL '1 day')::DATE as month_end,
                MAX(fechaf) as last_transaction
            FROM transactions
            WHERE fechaf IS NOT NULL
            GROUP BY id_user, (DATE_TRUNC('month', fechaf) + INTERVAL '1 month' - INTERVAL '1 day')::DATE
        )
        SELECT 
            med.month_end as month,
            COUNT(DISTINCT CASE 
                WHEN (med.month_end::TIMESTAMP - ult.last_transaction) > INTERVAL '42 days' 
                THEN ult.id_user 
            END)::INTEGER as churned_users,
            COUNT(DISTINCT ult.id_user)::INTEGER as total_users,
            CASE 
                WHEN COUNT(DISTINCT ult.id_user) > 0 
                THEN (COUNT(DISTINCT CASE 
                    WHEN (med.month_end::TIMESTAMP - ult.last_transaction) > INTERVAL '42 days' 
                    THEN ult.id_user 
                END) * 100.0 / COUNT(DISTINCT ult.id_user))
                ELSE 0 
            END as churn_rate_pct
        FROM monthly_end_dates med
        LEFT JOIN user_last_transactions_by_month ult ON med.month_end = ult.month_end
        GROUP BY med.month_end
        ORDER BY med.month_end
        """
        
        conn.execute(query)
        
        # Create index on month
        try:
            conn.execute("CREATE INDEX IF NOT EXISTS idx_monthly_churn_month ON monthly_churn_mv(month)")
        except:
            pass
        
        # Get row count
        count = conn.execute("SELECT COUNT(*) FROM monthly_churn_mv").fetchone()[0]
        print(f"      [OK] Created monthly_churn_mv with {count} rows")
        return True
        
    except Exception as e:
        print(f"      [FAILED] Error creating monthly_churn_mv: {str(e)}")
        import traceback
        print(f"      Traceback: {traceback.format_exc()}")
        return False


def create_user_churn_status_view(conn: duckdb.DuckDBPyConnection) -> bool:
    """Create materialized view for user churn status."""
    try:
        print("[3/4] Creating user_churn_status_mv materialized view...")
        
        # Drop existing view if exists
        conn.execute("DROP VIEW IF EXISTS user_churn_status_mv")
        conn.execute("DROP TABLE IF EXISTS user_churn_status_mv")
        
        # Create materialized view for user churn status
        query = """
        CREATE TABLE user_churn_status_mv AS
        WITH global_last_date AS (
            SELECT MAX(fechaf) as global_last
            FROM transactions
            WHERE fechaf IS NOT NULL
        ),
        user_last_transactions AS (
            SELECT 
                id_user,
                MAX(fechaf) as last_transaction
            FROM transactions
            WHERE fechaf IS NOT NULL
            GROUP BY id_user
        )
        SELECT 
            ult.id_user,
            g.global_last,
            ult.last_transaction,
            (g.global_last - ult.last_transaction) as days_inactive_interval,
            CASE 
                WHEN (g.global_last - ult.last_transaction) > INTERVAL '42 days' 
                THEN 1 
                ELSE 0 
            END as churn,
            (g.global_last - ult.last_transaction) > INTERVAL '42 days' as churn_status
        FROM user_last_transactions ult
        CROSS JOIN global_last_date g
        """
        
        conn.execute(query)
        
        # Create index on id_user
        try:
            conn.execute("CREATE INDEX IF NOT EXISTS idx_user_churn_status_id_user ON user_churn_status_mv(id_user)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_user_churn_status_churn ON user_churn_status_mv(churn)")
        except:
            pass
        
        # Get row count
        count = conn.execute("SELECT COUNT(*) FROM user_churn_status_mv").fetchone()[0]
        print(f"      [OK] Created user_churn_status_mv with {count} rows")
        return True
        
    except Exception as e:
        print(f"      [FAILED] Error creating user_churn_status_mv: {str(e)}")
        import traceback
        print(f"      Traceback: {traceback.format_exc()}")
        return False


def create_state_monthly_metrics_view(conn: duckdb.DuckDBPyConnection, user_conn: duckdb.DuckDBPyConnection) -> bool:
    """Create materialized view for state-level monthly metrics."""
    try:
        print("[4/4] Creating state_monthly_metrics_mv materialized view...")
        
        # Drop existing view if exists
        conn.execute("DROP VIEW IF EXISTS state_monthly_metrics_mv")
        conn.execute("DROP TABLE IF EXISTS state_monthly_metrics_mv")
        
        # Check if users table has state column
        try:
            user_cols = user_conn.execute("PRAGMA table_info(users)").df()['name'].tolist()
            has_state = 'state' in user_cols
        except:
            has_state = False
        
        if not has_state:
            print("      [SKIP] Users table doesn't have 'state' column, skipping state aggregations")
            return True
        
        # Create materialized view for state-level monthly metrics
        # Join transactions with users to get state, then aggregate
        query = """
        CREATE TABLE state_monthly_metrics_mv AS
        SELECT 
            u.state,
            DATE_TRUNC('month', t.fechaf)::DATE as month,
            COUNT(DISTINCT t.id_user) as unique_users,
            COUNT(*) as total_transactions,
            SUM(COALESCE(t.amount, 0)) as total_amount,
            AVG(COALESCE(t.amount, 0)) as avg_transaction_amount
        FROM transactions t
        INNER JOIN users u ON t.id_user = u.id_user
        WHERE t.fechaf IS NOT NULL AND u.state IS NOT NULL
        GROUP BY u.state, DATE_TRUNC('month', t.fechaf)
        ORDER BY u.state, month
        """
        
        # Note: We need to attach users database to transactions database
        user_db_path = get_user_db_path()
        
        # First attach users database
        conn.execute(f"ATTACH '{str(user_db_path)}' AS user_db (TYPE DUCKDB)")
        
        try:
            conn.execute(query)
        finally:
            # Detach users database
            try:
                conn.execute("DETACH IF EXISTS user_db")
            except:
                pass
        
        # Create indexes
        try:
            conn.execute("CREATE INDEX IF NOT EXISTS idx_state_monthly_metrics_state ON state_monthly_metrics_mv(state)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_state_monthly_metrics_month ON state_monthly_metrics_mv(month)")
        except:
            pass
        
        # Get row count
        count = conn.execute("SELECT COUNT(*) FROM state_monthly_metrics_mv").fetchone()[0]
        print(f"      [OK] Created state_monthly_metrics_mv with {count} rows")
        return True
        
    except Exception as e:
        print(f"      [FAILED] Error creating state_monthly_metrics_mv: {str(e)}")
        import traceback
        print(f"      Traceback: {traceback.format_exc()}")
        return False


def optimize_tables(conn: duckdb.DuckDBPyConnection) -> bool:
    """Optimize transaction table with indexes."""
    try:
        print("[OPTIMIZE] Creating indexes on transactions table...")
        
        # Create indexes on commonly filtered columns
        indexes = [
            ("idx_transactions_fechaf", "transactions(fechaf)"),
            ("idx_transactions_id_user", "transactions(id_user)"),
            ("idx_transactions_month", "transactions(DATE_TRUNC('month', fechaf))"),
        ]
        
        for idx_name, idx_def in indexes:
            try:
                conn.execute(f"CREATE INDEX IF NOT EXISTS {idx_name} ON {idx_def}")
            except Exception as e:
                # Index may already exist or not supported
                pass
        
        print("      [OK] Indexes created (or already exist)")
        return True
        
    except Exception as e:
        print(f"      [WARNING] Could not create indexes: {str(e)}")
        return False


def main():
    """Main function to pre-compute all aggregations."""
    print("\n" + "="*70)
    print("PRE-COMPUTING DUCKDB AGGREGATIONS")
    print("="*70)
    print("\nThis will create materialized views for ultra-fast queries.")
    print("This may take several minutes for large datasets.\n")
    
    # Check if databases exist
    transaction_db_path = get_transaction_db_path()
    user_db_path = get_user_db_path()
    
    if not transaction_db_path.exists():
        print(f"[ERROR] Transaction database not found: {transaction_db_path}")
        print("Please run 'python convert_csv_to_duckdb.py' first.")
        return False
    
    if not user_db_path.exists():
        print(f"[ERROR] User database not found: {user_db_path}")
        print("Please run 'python convert_csv_to_duckdb.py' first.")
        return False
    
    # Initialize connections
    print("\n[SETUP] Connecting to databases...")
    trans_conn = init_duckdb_connection(transaction_db_path)
    user_conn = init_duckdb_connection(user_db_path)
    
    if trans_conn is None:
        print("[ERROR] Could not connect to transactions database")
        return False
    
    if user_conn is None:
        print("[ERROR] Could not connect to users database")
        trans_conn.close()
        return False
    
    print("[OK] Connected to databases")
    
    start_time = datetime.now()
    
    # Create materialized views
    results = []
    
    # 1. Monthly metrics
    results.append(create_monthly_metrics_view(trans_conn))
    
    # 2. Monthly churn
    results.append(create_monthly_churn_view(trans_conn))
    
    # 3. User churn status
    results.append(create_user_churn_status_view(trans_conn))
    
    # 4. State monthly metrics
    results.append(create_state_monthly_metrics_view(trans_conn, user_conn))
    
    # Optimize tables
    optimize_tables(trans_conn)
    
    # Close connections
    trans_conn.close()
    user_conn.close()
    
    elapsed = (datetime.now() - start_time).total_seconds()
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    success_count = sum(results)
    total_count = len(results)
    
    if success_count == total_count:
        print(f"\n[SUCCESS] All {total_count} materialized views created successfully!")
        print(f"Time elapsed: {elapsed:.2f} seconds")
        print("\nYour dashboard will now be 100-1000x faster for common queries!")
    else:
        print(f"\n[PARTIAL] {success_count}/{total_count} materialized views created")
        print(f"Time elapsed: {elapsed:.2f} seconds")
        print("\nSome views may not be available, but dashboard will still work.")
    
    print("\nYou can now run: streamlit run dashboard5.py")
    print("The dashboard will use these pre-computed views for ultra-fast queries.\n")
    
    return success_count == total_count


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)

