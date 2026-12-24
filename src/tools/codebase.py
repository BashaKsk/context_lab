"""Source code the coding agent can read. Files are kept in memory and never executed."""

import io
import re
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import httpx

from src.rag.indexing import KeywordIndex

MAX_DOWNLOAD = 25_000_000
MAX_FILES = 2_000
MAX_FILE = 500_000
MAX_TOTAL = 60_000_000
CHUNK_LINES = 40
CODE_SUFFIXES = (
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".kt", ".go", ".rs", ".rb", ".php", ".cs", ".c", ".h",
    ".cpp", ".hpp", ".swift", ".scala", ".sh", ".sql", ".html", ".css", ".toml", ".yaml", ".yml", ".json",
)  # fmt: skip
_TEXT_SUFFIXES = (*CODE_SUFFIXES, ".md", ".txt", ".cfg", ".ini")
_SKIP_FOLDERS = {"node_modules", ".git", "dist", "build", "vendor", "__pycache__", ".venv"}
_SKIP_FILES = {"package-lock.json", "yarn.lock", "poetry.lock", "uv.lock", "pnpm-lock.yaml"}
_REPOSITORY = re.compile(r"^(?:https?://)?(?:www\.)?(?:github\.com/)?([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")


class CodeError(Exception):
    """The message is written for the user and the agent."""


@dataclass(frozen=True)
class CodePiece:
    path: str
    first: int
    last: int
    text: str

    @property
    def label(self) -> str:
        return f"{self.path}:{self.first}-{self.last}"


@dataclass
class CodeBase:
    files: dict[str, str] = field(default_factory=dict)
    _pieces: list[CodePiece] = field(default_factory=list)
    _index: KeywordIndex | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def add(self, files: dict[str, str]) -> None:
        with self._lock:
            merged = {**self.files, **files}
            if len(merged) > MAX_FILES:
                raise CodeError(f"That is more than {MAX_FILES:,} files.")
            if sum(map(len, merged.values())) > MAX_TOTAL:
                raise CodeError("That is more code than this session can hold.")
            self.files = merged
            self._index = None

    def clear(self) -> None:
        with self._lock:
            self.files, self._pieces, self._index = {}, [], None

    def add_upload(self, name: str, data: bytes) -> None:
        if len(data) > MAX_FILE:
            raise CodeError(f"{name} is larger than {MAX_FILE // 1000} KB.")
        try:
            self.add({PurePosixPath(name).name: data.decode("utf-8")})
        except UnicodeDecodeError:
            raise CodeError(f"{name} is not a text file.") from None

    def grep(self, text: str, limit: int = 20) -> list[CodePiece]:
        """Lines that contain the exact text, ignoring case, with two lines around each."""
        wanted, found = text.lower(), []
        if not wanted.strip():
            return found
        for path, content in self.files.items():
            lines = content.splitlines()
            for number, line in enumerate(lines, 1):
                if wanted in line.lower():
                    found.append(_piece(path, lines, number - 2, number + 2))
                    if len(found) == limit:
                        return found
        return found

    def search(self, query: str, limit: int = 6) -> list[CodePiece]:
        """Parts of files that share words with the query. Names such as loadUser are split into words."""
        with self._lock:
            if self._index is None:
                self._pieces = [
                    _piece(path, lines, start + 1, start + CHUNK_LINES)
                    for path, content in self.files.items()
                    if (lines := content.splitlines())
                    for start in range(0, len(lines), CHUNK_LINES)
                ]
                self._index = KeywordIndex([_words(f"{piece.path}\n{piece.text}") for piece in self._pieces])
            index, pieces = self._index, self._pieces
        return [pieces[position] for position, _ in index.search(_words(query), limit)]

    def read(self, path: str, first: int, last: int) -> CodePiece:
        content = self.files.get(path)
        if content is None:
            raise CodeError(f"There is no file called {path}. Use list_files to see the names.")
        lines = content.splitlines()
        if not 1 <= first <= max(1, len(lines)):
            raise CodeError(f"{path} has {len(lines)} lines.")
        return _piece(path, lines, first, min(last, first + 199))


def _piece(path: str, lines: list[str], first: int, last: int) -> CodePiece:
    first, last = max(1, first), min(len(lines), last)
    return CodePiece(path, first, last, "\n".join(lines[first - 1 : last]))


def _words(text: str) -> str:
    """Add the parts of snake_case and camelCase names, and keep the names themselves."""
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).replace("_", " ")
    return f"{text}\n{parts}"


def repository_name(text: str) -> str:
    match = _REPOSITORY.match(text.strip())
    if not match or ".." in text:
        raise CodeError("Give a public GitHub repository as owner/name.")
    return f"{match[1]}/{match[2]}"


def download_repository(name: str) -> dict[str, str]:
    """The text files of a public GitHub repository's default branch. Nothing is written to disk."""
    repository = repository_name(name)
    url = f"https://codeload.github.com/{repository}/zip/HEAD"
    data = bytearray()
    try:
        with httpx.stream("GET", url, timeout=30, headers={"User-Agent": "contextlab"}) as response:
            if response.status_code == 404:
                raise CodeError(f"{repository} was not found, or it is private.")
            response.raise_for_status()
            for part in response.iter_bytes():
                data += part
                if len(data) > MAX_DOWNLOAD:
                    raise CodeError(f"{repository} is larger than {MAX_DOWNLOAD // 1_000_000} MB.")
    except httpx.HTTPError as error:
        raise CodeError(f"GitHub could not be reached ({type(error).__name__}).") from None
    return read_archive(bytes(data), repository)


def read_archive(data: bytes, prefix: str) -> dict[str, str]:
    """Skips links, unsafe paths, large files and anything that is not text."""
    files: dict[str, str] = {}
    size = 0
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise CodeError("The download was not a readable archive.") from None
    with archive:
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            is_link = (entry.external_attr >> 16) & 0o170000 == 0o120000
            unsafe = path.is_absolute() or ".." in path.parts or "\\" in entry.filename
            unwanted = _SKIP_FOLDERS & set(path.parts) or path.name in _SKIP_FILES
            if entry.is_dir() or is_link or unsafe or unwanted or path.suffix.lower() not in _TEXT_SUFFIXES:
                continue
            if entry.file_size > MAX_FILE:
                continue
            with archive.open(entry) as source:
                content = source.read(MAX_FILE + 1)  # the size in the listing can lie
            size += len(content)
            if len(content) > MAX_FILE or size > MAX_TOTAL:
                continue
            if len(files) == MAX_FILES:
                break
            try:
                # GitHub puts everything in one top folder, which the repository's name replaces.
                files["/".join([prefix, *path.parts[1:]])] = content.decode("utf-8")
            except UnicodeDecodeError:
                continue
    if not files:
        raise CodeError(f"{prefix} has no readable source files.")
    return files
