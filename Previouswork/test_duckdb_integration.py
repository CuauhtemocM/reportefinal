"""
Test script to verify DuckDB integration with dashboard4.py

This script tests all DuckDB query functions and integration points
to ensure dashboard4.py works correctly with DuckDB databases.
"""

import duckdb
import pandas as pd
from pathlib import Path
from datetime import date, datetime
from src.duckdb_loader import (
    check_duckdb_databases_exist,
    query_transactions,
    query_users,
    get_date_range_from_transactions,
    load_preprocessed_monthly_churn_duckdb,
    load_preprocessed_churn_status_duckdb,
    load_preprocessed_monthly_metrics_duckdb,
    get_transaction_db_path,
    get_user_db_path,
    get_monthly_churn_db_path,
    get_churn_status_db_path,
    get_monthly_metrics_db_path
)

# Test results
tests_passed = 0
tests_failed = 0
issues = []


def test_result(test_name, passed, message=""):
    """Record test result."""
    global tests_passed, tests_failed
    if passed:
        tests_passed += 1
        print(f"[PASS] {test_name}")
        if message:
            print(f"       {message}")
    else:
        tests_failed += 1
        print(f"[FAIL] {test_name}")
        if message:
            print(f"       {message}")
        issues.append(f"{test_name}: {message}")


print("=" * 70)
print("DuckDB Integration Verification")
print("=" * 70)
print()

# ============================================================================
# Step 1: Verify DuckDB Database Files Exist and Are Accessible
# ============================================================================
print("Step 1: Verifying DuckDB Database Files")
print("-" * 70)

required_dbs = [
    ("transactions", get_transaction_db_path()),
    ("users", get_user_db_path()),
    ("monthly_churn", get_monthly_churn_db_path()),
    ("churn_status", get_churn_status_db_path()),
    ("monthly_metrics", get_monthly_metrics_db_path())
]

all_exist, missing = check_duckdb_databases_exist()
test_result("check_duckdb_databases_exist() returns correct status", 
            all_exist, f"Missing: {', '.join(missing) if missing else 'None'}")

for name, db_path in required_dbs:
    exists = db_path.exists()
    test_result(f"Database file exists: {name}.duckdb", exists, 
                f"Path: {db_path}" if exists else f"Missing: {db_path}")

print()

# ============================================================================
# Step 2: Test Table and Column Structure
# ============================================================================
print("Step 2: Verifying Table and Column Structure")
print("-" * 70)

# Test transactions table
try:
    db_path = get_transaction_db_path()
    if db_path.exists():
        conn = duckdb.connect(str(db_path), read_only=True)
        tables = conn.execute("SHOW TABLES").df()
        has_transactions = 'transactions' in tables['name'].values if len(tables) > 0 else False
        test_result("transactions table exists", has_transactions)
        
        if has_transactions:
            cols = conn.execute("DESCRIBE transactions").df()
            col_names = cols['column_name'].tolist()
            has_fechaf = 'fechaf' in col_names
            has_id_user = 'id_user' in col_names
            has_state = 'state' in col_names
            test_result("transactions has fechaf column", has_fechaf)
            test_result("transactions has id_user column", has_id_user)
            test_result("transactions has state column", has_state)
            
            # Get sample to check types
            sample = conn.execute("SELECT * FROM transactions LIMIT 1").df()
            test_result("Can query transactions table", len(sample) >= 0, 
                       f"Sample columns: {list(sample.columns)}")
        
        conn.close()
except Exception as e:
    test_result("transactions table verification", False, str(e))

# Test users table
try:
    db_path = get_user_db_path()
    if db_path.exists():
        conn = duckdb.connect(str(db_path), read_only=True)
        tables = conn.execute("SHOW TABLES").df()
        has_users = 'users' in tables['name'].values if len(tables) > 0 else False
        test_result("users table exists", has_users)
        
        if has_users:
            cols = conn.execute("DESCRIBE users").df()
            col_names = cols['column_name'].tolist()
            has_id_user = 'id_user' in col_names
            has_state = 'state' in col_names
            test_result("users has id_user column", has_id_user)
            test_result("users has state column", has_state)
        
        conn.close()
except Exception as e:
    test_result("users table verification", False, str(e))

# Test pre-processed tables
for table_name, db_getter in [
    ("monthly_churn", get_monthly_churn_db_path),
    ("churn_status", get_churn_status_db_path),
    ("monthly_metrics", get_monthly_metrics_db_path)
]:
    try:
        db_path = db_getter()
        if db_path.exists():
            conn = duckdb.connect(str(db_path), read_only=True)
            tables = conn.execute("SHOW TABLES").df()
            has_table = table_name in tables['name'].values if len(tables) > 0 else False
            test_result(f"{table_name} table exists", has_table)
            conn.close()
    except Exception as e:
        test_result(f"{table_name} table verification", False, str(e))

print()

# ============================================================================
# Step 3: Test DuckDB Query Functions
# ============================================================================
print("Step 3: Testing DuckDB Query Functions")
print("-" * 70)

# Test query_transactions() - no filters
try:
    df, error = query_transactions()
    if error:
        test_result("query_transactions() - no filters", False, error)
    elif df is None or len(df) == 0:
        test_result("query_transactions() - no filters", False, "Returned empty result")
    else:
        test_result("query_transactions() - no filters", True, 
                   f"Returned {len(df):,} rows")
        # Check fechaf is datetime
        if 'fechaf' in df.columns:
            is_datetime = pd.api.types.is_datetime64_any_dtype(df['fechaf'])
            test_result("query_transactions() - fechaf is datetime", is_datetime)
except Exception as e:
    test_result("query_transactions() - no filters", False, str(e))

# Test query_transactions() - with date filter
try:
    # Get date range first
    min_date, max_date, has_data = get_date_range_from_transactions()
    if has_data and min_date and max_date:
        # Use last 30 days
        start_date = max_date - pd.Timedelta(days=30)
        date_range = (start_date, max_date)
        df, error = query_transactions(date_range=date_range)
        if error:
            test_result("query_transactions() - date filter", False, error)
        else:
            test_result("query_transactions() - date filter", True, 
                       f"Returned {len(df):,} rows")
except Exception as e:
    test_result("query_transactions() - date filter", False, str(e))

# Test query_users()
try:
    df, error = query_users()
    if error:
        test_result("query_users() - no filters", False, error)
    elif df is None or len(df) == 0:
        test_result("query_users() - no filters", False, "Returned empty result")
    else:
        test_result("query_users() - no filters", True, 
                   f"Returned {len(df):,} rows")
        
        # Test with state filter
        if 'state' in df.columns and len(df) > 0:
            sample_states = df['state'].dropna().unique()[:3].tolist()
            if sample_states:
                df_filtered, error = query_users(states=sample_states)
                if error:
                    test_result("query_users() - state filter", False, error)
                else:
                    test_result("query_users() - state filter", True, 
                               f"Returned {len(df_filtered):,} rows for states: {sample_states}")
except Exception as e:
    test_result("query_users()", False, str(e))

# Test get_date_range_from_transactions()
try:
    min_date, max_date, has_data = get_date_range_from_transactions()
    test_result("get_date_range_from_transactions()", has_data,
               f"Min: {min_date}, Max: {max_date}" if has_data else "No data")
    if has_data:
        is_date_type = isinstance(min_date, date) and isinstance(max_date, date)
        test_result("get_date_range_from_transactions() returns date objects", is_date_type)
except Exception as e:
    test_result("get_date_range_from_transactions()", False, str(e))

print()

# ============================================================================
# Step 4: Test Pre-processed Data Loading Functions
# ============================================================================
print("Step 4: Testing Pre-processed Data Loading Functions")
print("-" * 70)

# Test load_preprocessed_monthly_churn_duckdb()
try:
    df = load_preprocessed_monthly_churn_duckdb()
    if df is None:
        test_result("load_preprocessed_monthly_churn_duckdb()", False, "Returned None")
    elif len(df) == 0:
        test_result("load_preprocessed_monthly_churn_duckdb()", False, "Returned empty DataFrame")
    else:
        test_result("load_preprocessed_monthly_churn_duckdb()", True, 
                   f"Returned {len(df)} rows")
        if 'month' in df.columns:
            is_datetime = pd.api.types.is_datetime64_any_dtype(df['month'])
            test_result("load_preprocessed_monthly_churn_duckdb() - month is datetime", is_datetime)
        expected_cols = ['month', 'churned_users', 'total_users', 'churn_rate_pct']
        has_cols = all(col in df.columns for col in expected_cols)
        test_result("load_preprocessed_monthly_churn_duckdb() - has expected columns", has_cols)
except Exception as e:
    test_result("load_preprocessed_monthly_churn_duckdb()", False, str(e))

# Test load_preprocessed_churn_status_duckdb()
try:
    df = load_preprocessed_churn_status_duckdb()
    if df is None:
        test_result("load_preprocessed_churn_status_duckdb()", False, "Returned None")
    elif len(df) == 0:
        test_result("load_preprocessed_churn_status_duckdb()", False, "Returned empty DataFrame")
    else:
        test_result("load_preprocessed_churn_status_duckdb()", True, 
                   f"Returned {len(df):,} rows")
        has_churn = 'churn' in df.columns
        test_result("load_preprocessed_churn_status_duckdb() - has churn column", has_churn)
except Exception as e:
    test_result("load_preprocessed_churn_status_duckdb()", False, str(e))

# Test load_preprocessed_monthly_metrics_duckdb()
try:
    df = load_preprocessed_monthly_metrics_duckdb()
    if df is None:
        test_result("load_preprocessed_monthly_metrics_duckdb()", False, "Returned None")
    elif len(df) == 0:
        test_result("load_preprocessed_monthly_metrics_duckdb()", False, "Returned empty DataFrame")
    else:
        test_result("load_preprocessed_monthly_metrics_duckdb()", True, 
                   f"Returned {len(df)} rows")
        if 'month' in df.columns:
            is_datetime = pd.api.types.is_datetime64_any_dtype(df['month'])
            test_result("load_preprocessed_monthly_metrics_duckdb() - month is datetime", is_datetime)
except Exception as e:
    test_result("load_preprocessed_monthly_metrics_duckdb()", False, str(e))

print()

# ============================================================================
# Step 5: Test Complex Queries
# ============================================================================
print("Step 5: Testing Complex Query Combinations")
print("-" * 70)

# Test query_transactions with combined filters
try:
    # Get sample data
    all_transactions, _ = query_transactions()
    if all_transactions is not None and len(all_transactions) > 0:
        # Get date range
        min_date, max_date, _ = get_date_range_from_transactions()
        
        if min_date and max_date:
            # Test date filter
            date_range = (min_date, max_date)
            df, error = query_transactions(date_range=date_range)
            test_result("query_transactions() - date range filter", 
                       df is not None and len(df) > 0,
                       f"Returned {len(df):,} rows" if df is not None else error)
            
            # Test with user_ids if available
            if 'id_user' in all_transactions.columns:
                sample_user_ids = all_transactions['id_user'].dropna().unique()[:10].tolist()
                if sample_user_ids:
                    df, error = query_transactions(user_ids=sample_user_ids)
                    test_result("query_transactions() - user_ids filter",
                               df is not None and len(df) > 0,
                               f"Returned {len(df):,} rows" if df is not None else error)
            
            # Test with state filter if available
            if 'state' in all_transactions.columns:
                sample_states = all_transactions['state'].dropna().unique()[:3].tolist()
                if sample_states:
                    df, error = query_transactions(states=sample_states)
                    test_result("query_transactions() - state filter",
                               df is not None and len(df) > 0,
                               f"Returned {len(df):,} rows for states {sample_states}" if df is not None else error)
except Exception as e:
    test_result("Complex query combinations", False, str(e))

print()

# ============================================================================
# Step 6: Performance Testing
# ============================================================================
print("Step 6: Performance Testing")
print("-" * 70)

import time

# Test query performance
try:
    start = time.time()
    df, error = query_transactions()
    elapsed = time.time() - start
    
    if df is not None:
        test_result("query_transactions() performance", elapsed < 5.0,
                   f"Query took {elapsed:.2f} seconds ({len(df):,} rows)")
    else:
        test_result("query_transactions() performance", False, error)
except Exception as e:
    test_result("query_transactions() performance", False, str(e))

# Test date range query performance
try:
    start = time.time()
    min_date, max_date, has_data = get_date_range_from_transactions()
    elapsed = time.time() - start
    
    if has_data:
        test_result("get_date_range_from_transactions() performance", elapsed < 1.0,
                   f"Query took {elapsed:.3f} seconds")
except Exception as e:
    test_result("get_date_range_from_transactions() performance", False, str(e))

print()

# ============================================================================
# Summary
# ============================================================================
print("=" * 70)
print("TEST SUMMARY")
print("=" * 70)
print(f"Tests Passed: {tests_passed}")
print(f"Tests Failed: {tests_failed}")
print(f"Total Tests: {tests_passed + tests_failed}")
print()

if issues:
    print("ISSUES FOUND:")
    print("-" * 70)
    for issue in issues:
        print(f"  - {issue}")
    print()

if tests_failed == 0:
    print("[SUCCESS] All tests passed! DuckDB integration is working correctly.")
else:
    print(f"[WARNING] {tests_failed} test(s) failed. Review issues above.")


