"""
Response Module
Formats and prepares the final response.
"""

class ResponseHandler:
    def __init__(self):
        pass

    def format_response(self, response: str, sources: list = None) -> dict:
        """
        Format the response with optional sources.
        """
        result = {"answer": response}
        if sources:
            result["sources"] = sources
        return result