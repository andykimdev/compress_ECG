"""Model IDs shared by the timing tables and the Validation audit."""

MODEL_LABELS = {
    "mini_fp32": "EchoNext-Mini FP32",
    "teacher_fp32": "Teacher FP32",
    "student_fp32": "Student FP32",
    "student_fp16": "Student FP16",
    "student_int8_post": "Student INT8 PTQ",
    "student_fp32_onnx": "Student FP32 ONNX",
}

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
