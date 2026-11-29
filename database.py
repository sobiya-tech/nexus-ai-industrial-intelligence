import sqlite3
from config import DATABASE_PATH


def get_connection():

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    connection = get_connection()

    cursor = connection.cursor()

    # Machine information
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS machines (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            machine_name TEXT NOT NULL,

            machine_type TEXT,

            location TEXT,

            status TEXT DEFAULT 'Active',

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

        )
    """)

    # Prediction history
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            machine_id INTEGER,

            prediction_type TEXT,

            prediction_result TEXT,

            risk_score REAL,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (machine_id) REFERENCES machines(id)

        )
    """)

    # Maintenance records
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS maintenance (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            machine_id INTEGER,

            maintenance_type TEXT,

            description TEXT,

            maintenance_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (machine_id) REFERENCES machines(id)

        )
    """)

    connection.commit()

    connection.close()


def add_machine(name, machine_type, location):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO machines
        (machine_name, machine_type, location)

        VALUES (?, ?, ?)
    """, (name, machine_type, location))

    connection.commit()

    machine_id = cursor.lastrowid

    connection.close()

    return machine_id


def get_all_machines():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT * FROM machines ORDER BY id DESC
    """)

    machines = [
        dict(row) for row in cursor.fetchall()
    ]

    connection.close()

    return machines


def save_prediction(
    machine_id,
    prediction_type,
    result,
    risk_score
):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO predictions
        (
            machine_id,
            prediction_type,
            prediction_result,
            risk_score
        )

        VALUES (?, ?, ?, ?)
    """, (
        machine_id,
        prediction_type,
        result,
        risk_score
    ))

    connection.commit()

    connection.close()


def get_prediction_history():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
    """)

    records = [
        dict(row) for row in cursor.fetchall()
    ]

    connection.close()

    return records


if __name__ == "__main__":

    initialize_database()

    print("NEXUS AI Database initialized successfully.")
