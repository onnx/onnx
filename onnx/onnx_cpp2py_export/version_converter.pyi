class ConvertError(Exception): ...

# Where the first bytes are a serialized ModelProto. Returns the converted
# ModelProto bytes and the warning messages emitted during conversion.
def convert_version(bytes: bytes, target: int) -> tuple[bytes, list[str]]: ...  # noqa: A002
