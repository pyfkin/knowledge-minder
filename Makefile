.PHONY: check

check:
	./backend/.venv/bin/python -I -S -B backend/verify.py
