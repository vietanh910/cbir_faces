"""Prepare the local CBIR database, model and index for setup.ps1."""

import getpass
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import mysql.connector
from mysql.connector import errorcode

from src.config import load_config, project_path, read_connection_settings
from src.database import FeatureDB
from src.normalizer import load_index

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def run_module(module: str, *arguments: str) -> None:
    """Run one project check with the same virtual-environment interpreter."""
    subprocess.run([sys.executable, "-m", module, *arguments], check=True)


def create_env(path: Path) -> None:
    """Fill the sample configuration once, prompting for a concealed password."""
    if path.exists():
        return
    if not sys.stdin.isatty():
        raise ValueError("Mở PowerShell tương tác hoặc tạo .env từ .env.example trước khi chạy.")
    user = input("Tài khoản MySQL trên máy này [root]: ").strip() or "root"
    password = getpass.getpass("Mật khẩu MySQL (không hiện khi nhập): ")
    if not password:
        raise ValueError("Cần nhập mật khẩu MySQL trước khi tạo .env.")
    settings = {"MYSQL_USER": user, "MYSQL_PASSWORD": password}
    template = project_path(".env.example").read_text(encoding="utf-8-sig")
    lines = []
    for line in template.splitlines():
        key, separator, _ = line.partition("=")
        if separator and key in settings:
            value = settings[key].replace("\\", "\\\\").replace('"', '\\"')
            line = f'{key}="{value}"'
        lines.append(line)
    with path.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def ensure_model(path: Path) -> None:
    """Install the pinned MediaPipe model when the configured file is absent."""
    if path.is_file():
        return
    print(f"Đang tải Face Landmarker vào {path}…", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        partial = Path(directory) / path.name
        try:
            with urlopen(MODEL_URL, timeout=30) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
        except OSError as exc:
            raise OSError(f"{exc}. Tải thủ công từ {MODEL_URL} rồi lưu vào {path}.") from exc
        if hashlib.sha256(partial.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("SHA-256 của model vừa tải không đúng. Hãy kiểm tra nguồn tải rồi chạy lại.")
        if not path.exists():
            partial.rename(path)


def ensure_database(path: Path) -> None:
    """Create cbir_faces on this machine only when MySQL reports it is absent."""
    settings = read_connection_settings(path)
    if settings["host"] not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Setup chỉ thao tác với MySQL cục bộ. Kiểm tra MYSQL_HOST trong .env.")
    try:
        with mysql.connector.connect(**settings):
            return
    except mysql.connector.Error as exc:
        if exc.errno != errorcode.ER_BAD_DB_ERROR:
            raise
    del settings["database"]
    with mysql.connector.connect(**settings) as connection, connection.cursor() as cursor:
        cursor.execute(
            "CREATE DATABASE IF NOT EXISTS cbir_faces "
            "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )


def indexed_images(env_path: Path) -> int:
    """Count existing images, treating a freshly created schema as empty."""
    try:
        with FeatureDB(env_path) as db:
            return len(db.get_image_refs())
    except mysql.connector.Error as exc:
        if exc.errno != errorcode.ER_NO_SUCH_TABLE:
            raise
        return 0


def main() -> int:
    """Run the checks and bring a fresh or partially initialized clone online."""
    try:
        config = load_config()
        paths = config["paths"]
        run_module("scripts.check_dataset")
        env_path = project_path(paths["env_file"])
        create_env(env_path)
        ensure_database(env_path)
        run_module("scripts.check_mysql")
        ensure_model(project_path(paths["model_file"]))
        count = indexed_images(env_path)
        if count < config["dataset"]["image_count"]:
            run_module("scripts.check_dataset", "--landmarks")
            run_module("scripts.build_index")
        else:
            print(f"Đã có {count} ảnh trong chỉ mục. Đang kiểm tra dữ liệu đã lưu.", flush=True)
        run_module("scripts.verify_index")
        with FeatureDB(env_path) as db:
            index = load_index(db, config["database"]["batch_size"])
        print(f"Sẵn sàng tìm kiếm trên {index.image_ids.size} ảnh.")
    except subprocess.CalledProcessError as exc:
        print(f"Dừng tại {exc.cmd[2]} (mã thoát {exc.returncode}).", file=sys.stderr)
        return 1
    except (mysql.connector.Error, OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
