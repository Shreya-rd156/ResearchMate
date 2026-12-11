"""Prove the installed libraries import and expose the functions we will call.

These names were checked against the packages in the virtual environment.
Later phases use them. This test only confirms the install is real.
"""

import faiss
import pandas
import pymupdf
import streamlit
from google import genai
from sentence_transformers import SentenceTransformer


def test_libraries_expose_the_apis_we_will_use():
    assert hasattr(pymupdf, "open")
    assert hasattr(faiss, "IndexFlatIP")
    assert hasattr(faiss, "normalize_L2")
    assert hasattr(genai, "Client")
    assert hasattr(SentenceTransformer, "encode")
    assert hasattr(pandas, "DataFrame")
    assert hasattr(streamlit, "write")
