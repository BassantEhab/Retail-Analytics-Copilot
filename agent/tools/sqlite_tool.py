"""SQLite database tool with schema introspection."""
import sqlite3
from typing import List, Dict, Tuple, Any, Optional
from dataclasses import dataclass


@dataclass
class SchemaInfo:
    """Information about a single table."""
    name: str
    columns: List[Dict[str, str]]  # [{name, type}, ...]
    pk: List[str]


class SQLiteDB:
    """Safe SQLite database accessor with schema introspection."""

    def __init__(self, db_path: str = "data/northwind.sqlite"):
        """
        Initialize database connection.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.conn = None
        self._connect()

    def _connect(self) -> None:
        """Establish database connection."""
        try:
            self.conn = sqlite3.connect(self.db_path)
            self.conn.row_factory = sqlite3.Row
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to connect to database: {e}")

    def get_schema(self) -> Dict[str, SchemaInfo]:
        """
        Get schema information for all tables.

        Returns:
            Dict mapping table name to SchemaInfo
        """
        schema = {}
        tables = self.get_table_names()

        for table_name in tables:
            columns = self._get_table_columns(table_name)
            pk = self._get_primary_keys(table_name)
            schema[table_name] = SchemaInfo(
                name=table_name,
                columns=columns,
                pk=pk,
            )

        return schema

    def get_table_names(self) -> List[str]:
        """Get all table names in database."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        return [row[0] for row in cursor.fetchall()]

    def _get_table_columns(self, table_name: str) -> List[Dict[str, str]]:
        """Get columns info for a table via PRAGMA."""
        cursor = self.conn.cursor()
        try:
            # Use quoted table name to handle spaces in table names
            cursor.execute(f'PRAGMA table_info([{table_name}])')
            rows = cursor.fetchall()
            columns = []
            for row in rows:
                columns.append({
                    "name": row[1],
                    "type": row[2],
                })
            return columns
        except sqlite3.Error:
            return []

    def _get_primary_keys(self, table_name: str) -> List[str]:
        """Get primary key columns for a table."""
        cursor = self.conn.cursor()
        try:
            # Use quoted table name to handle spaces in table names
            cursor.execute(f'PRAGMA primary_key([{table_name}])')
            rows = cursor.fetchall()
            pk = []
            for row in rows:
                pk.append(row[1])
            return pk
        except sqlite3.Error:
            return []

    def execute_query(self, query: str) -> Tuple[bool, Any, str]:
        """
        Execute a SELECT query safely.

        Args:
            query: SQL query string

        Returns:
            Tuple of (success: bool, result: list or None, error: str)
            - On success: (True, list of row dicts, "")
            - On failure: (False, None, error_message)
        """
        if not query.strip().upper().startswith("SELECT"):
            return (False, None, "Only SELECT queries allowed")

        try:
            cursor = self.conn.cursor()
            cursor.execute(query)
            rows = cursor.fetchall()

            # Convert rows to list of dicts
            results = []
            if rows:
                col_names = [description[0] for description in cursor.description]
                for row in rows:
                    results.append({col: row[col] for col in col_names})

            return (True, results, "")

        except sqlite3.Error as e:
            return (False, None, str(e))
        except Exception as e:
            return (False, None, f"Unexpected error: {str(e)}")

    def get_schema_description(self) -> str:
        """Get human-readable schema description with relationships."""
        schema = self.get_schema()
        lines = ["Available Tables:"]

        for table_name, info in sorted(schema.items()):
            lines.append(f"\n[{table_name}]:")
            for col in info.columns:
                pk_marker = " (PK)" if col["name"] in info.pk else ""
                lines.append(f"  - {col['name']}: {col['type']}{pk_marker}")

        # Add key relationships
        lines.append("\n\nKey Table Relationships:")
        lines.extend([
            "- Products.CategoryID -> Categories.CategoryID",
            "- Products.SupplierID -> Suppliers.SupplierID",
            "- Orders.CustomerID -> Customers.CustomerID",
            "- Orders.EmployeeID -> Employees.EmployeeID",
            "- Orders.ShipVia -> Shippers.ShipperID",
            "- [Order Details].OrderID -> Orders.OrderID",
            "- [Order Details].ProductID -> Products.ProductID",
            "- Employees.ReportsTo -> Employees.EmployeeID",
        ])

        lines.append("\n\nNote: 'Order Details' table has a space in the name - use [Order Details] or 'Order Details' in queries")

        return "\n".join(lines)

    def get_slim_schema_description(self) -> str:
        """Get minimal schema for NL-to-SQL (retail analytics only)."""
        return """Available Tables for Retail Analytics:

[Categories]
  - CategoryID: INTEGER (PK)
  - CategoryName: TEXT

[Products]
  - ProductID: INTEGER (PK)
  - ProductName: TEXT
  - CategoryID: INTEGER (FK)
  - UnitPrice: NUMERIC

[Orders]
  - OrderID: INTEGER (PK)
  - OrderDate: TEXT
  - CustomerID: TEXT (FK)

[Order Details]
  - OrderID: INTEGER (PK)
  - ProductID: INTEGER (PK)
  - Quantity: INTEGER
  - UnitPrice: NUMERIC
  - Discount: REAL

[Customers]
  - CustomerID: TEXT (PK)
  - CompanyName: TEXT

Key Relationships:
- Products.CategoryID -> Categories.CategoryID
- Orders.CustomerID -> Customers.CustomerID
- [Order Details].OrderID -> Orders.OrderID
- [Order Details].ProductID -> Products.ProductID

Note: Use [Order Details] (with brackets) for the table with a space in its name."""

    def close(self) -> None:
        """Close database connection."""
        if self.conn:
            self.conn.close()

    def __del__(self) -> None:
        """Cleanup on deletion."""
        self.close()


if __name__ == "__main__":
    # Test database tool
    db = SQLiteDB("data/northwind.sqlite")

    # Print schema
    print("Database Schema:")
    print(db.get_schema_description())

    # Test queries
    print("\n" + "="*60)
    print("Test Queries:")

    test_queries = [
        "SELECT COUNT(*) as total_orders FROM Orders",
        "SELECT CompanyName, Country FROM Customers LIMIT 3",
        "SELECT COUNT(*) as total_products FROM Products",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        success, results, error = db.execute_query(query)
        if success:
            print(f"  Results: {results}")
        else:
            print(f"  Error: {error}")

    db.close()
