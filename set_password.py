"""Set or change the password that protects the app.

Usage:
    python set_password.py

Only a salted scrypt hash is saved (in storage/auth.json); the password itself
is never written anywhere. Restart the server after changing the password.
"""
import getpass

from app.config import get_settings
from app.security import MIN_PASSWORD_LENGTH, PasswordFile, hash_password


def main() -> None:
    store = PasswordFile(get_settings().storage_dir / "auth.json")
    if store.exists():
        print("A password is already set. Entering a new one replaces it.")

    password = getpass.getpass(f"New password (at least {MIN_PASSWORD_LENGTH} characters, not shown as you type): ")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise SystemExit(f"Too short. Use at least {MIN_PASSWORD_LENGTH} characters.")
    if getpass.getpass("Type it again: ") != password:
        raise SystemExit("The two entries do not match. Nothing was changed.")

    store.save(hash_password(password))
    print("Password saved. If the server is running, restart it and sign in again.")


if __name__ == "__main__":
    main()
