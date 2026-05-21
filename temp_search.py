import re

filepath = "main.py"
with open(filepath, "r", encoding="utf-8") as f:
    lines = f.readlines()

print("=== 1. YELLOW COLOR LINES ===")
for i, line in enumerate(lines):
    if "yellow" in line.lower():
        print(f"Line {i+1}: {line.strip()}")

print("\n=== 2. CONFIG / JSON LINES ===")
for i, line in enumerate(lines):
    if "config" in line.lower() or "json" in line.lower():
        if "import" not in line and len(line.strip()) > 5:
            print(f"Line {i+1}: {line.strip()}")

print("\n=== 3. AUTO_SAVE / CHECKBOX LINES ===")
for i, line in enumerate(lines):
    if "auto" in line.lower() or "save" in line.lower():
        if "def " in line or "check" in line or "var" in line:
            print(f"Line {i+1}: {line.strip()}")

print("\n=== 4. MODEL LOADING / CHANGE LINES ===")
for i, line in enumerate(lines):
    if "def " in line and ("model" in line.lower() or "change" in line.lower() or "load" in line.lower()):
        print(f"Line {i+1}: {line.strip()}")
