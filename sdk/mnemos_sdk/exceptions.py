"""SDK 异常定义"""


class MnemosError(Exception):
    """Mnemos SDK 基础异常"""

    pass


class MnemosConnectionError(MnemosError):
    """连接失败异常"""

    def __init__(self, message: str, original_error: Exception | None = None):
        super().__init__(message)
        self.original_error = original_error


class MnemosAPIError(MnemosError):
    """API 调用错误异常"""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        response_body: dict | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


class MnemosValidationError(MnemosError):
    """输入验证错误异常"""

    def __init__(self, message: str, field: str | None = None):
        super().__init__(message)
        self.field = field


class MnemosTimeoutError(MnemosError):
    """请求超时异常"""

    def __init__(self, message: str = "Request timeout"):
        super().__init__(message)
