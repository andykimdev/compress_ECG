"""Model IDs shared by the timing tables and the Validation audit."""

_ALIASES = {
    "mini": "mini_fp32",
    "teacher": "teacher_fp32",
    "student": "student_fp32",
    "student_int8": "student_int8_post",
    "student_int8_onnx": "student_int8_post",
}


def deployment_model(name: str) -> str:
    """Keep precision and runtime distinctions that affect the audit join."""
    return _ALIASES.get(name, name)
