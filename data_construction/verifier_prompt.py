"""
Prompt of the verifier (step2_verify_answer.py).
"""

VERIFY_ANSWER_SYSTEM_PROMPT = """You are given an image and a single yes/no question about the image.

Look carefully at the WHOLE image, including small, background, or partially visible content,
before answering.

- If the answer to the question is 'No', answer with exactly: No
- If the answer to the question is 'Yes', do not just say yes: provide a detailed caption
  describing the relevant content inside the image (what it is, where it is, and its visible
  details).

Base your answer only on what is actually visible in the image. Do not guess or assume."""
