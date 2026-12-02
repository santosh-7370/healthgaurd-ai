"""Simple local authentication (user_id + hashed password) stored in users.csv."""
import hashlib
import os

import pandas as pd

USERS_FILE = "users.csv"
COLUMNS = ["user_id", "password_hash"]


def _hash(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _load_users() -> pd.DataFrame:
    if not os.path.exists(USERS_FILE):
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(USERS_FILE, dtype=str, keep_default_na=False)


def register_user(user_id: str, password: str) -> tuple[bool, str]:
    """Create a new user account. Returns (success, message)."""
    user_id = user_id.strip()
    if not user_id or not password:
        return False, "User ID and password cannot be empty."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."

    users = _load_users()
    if user_id in users["user_id"].values:
        return False, "This User ID already exists. Please log in instead."

    new_row = pd.DataFrame([{"user_id": user_id, "password_hash": _hash(password)}])
    if os.path.exists(USERS_FILE):
        new_row.to_csv(USERS_FILE, mode="a", header=False, index=False)
    else:
        new_row.to_csv(USERS_FILE, index=False)
    return True, "Account created! You can now log in."


def authenticate_user(user_id: str, password: str) -> bool:
    """Verify user_id and password against users.csv."""
    user_id = user_id.strip()
    users = _load_users()
    match = users[users["user_id"] == user_id]
    if match.empty:
        return False
    return match.iloc[0]["password_hash"] == _hash(password)