
import psycopg
from psycopg.rows import dict_row


def get_customer_from_db(name: str) -> dict | None:
    """
    get_customer_from_db is a repository function: a python code that 
    interacts with the database to retrieve or update the data.

    Detail: Looks up one customer in PostgreSQL.

    Returns a dictionary if found, otherwise None.
    Database errors are allowed to propagate.
    """

    with psycopg.connect(
        dbname="ai_support",
        host="localhost",
        port=5432,
        connect_timeout=5,
        row_factory=dict_row,
    ) as conn:

        with conn.cursor() as cursor:
            """
                using paramterized query below to prevent SQL injection
                as it separates SQL query from the data.
                Note: it doesn't replace database permissions
            """
            cursor.execute(
                """
                SELECT
                    id,
                    name,
                    plan,
                    storage_used_gb,
                    storage_limit_gb
                FROM customers
                WHERE name = %s
                """,
                (name,),
            )

            customer = cursor.fetchone()

            if customer is None:
                return None

            # PostgreSQL NUMERIC becomes Python Decimal.
            # Convert these sample storage quantities
            # to JSON-compatible numbers.
            customer["storage_used_gb"] = float(
                customer["storage_used_gb"]
            )
            customer["storage_limit_gb"] = float(
                customer["storage_limit_gb"]
            )

            return customer
