import sqlite3
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment


conn = sqlite3.connect("patients.db")
cur = conn.cursor()


cur.execute("SELECT * FROM patients")
columns = [desc[0] for desc in cur.description]
rows = cur.fetchall()
conn.close()


df = pd.DataFrame(rows, columns=columns)


output_file = "patients_export.xlsx"
df.to_excel(output_file, index=False, sheet_name="Patients")

# Step 4: Apply formatting with openpyxl
wb = load_workbook(output_file)
ws = wb["Patients"]


header_fill = PatternFill("solid", start_color="4472C4")  # Blue background
header_font = Font(bold=True, color="FFFFFF", name="Arial")  # White text

for cell in ws[1]:  # Row 1 = headers
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = Alignment(horizontal="center")

for col in ws.columns:
    max_len = max(len(str(cell.value)) if cell.value else 0 for cell in col)
    ws.column_dimensions[col[0].column_letter].width = max_len + 4


light_blue = PatternFill("solid", start_color="DCE6F1")
for i, row in enumerate(ws.iter_rows(min_row=2), start=2):
    if i % 2 == 0:
        for cell in row:
            cell.fill = light_blue

wb.save(output_file)
print(f"Exported {len(df)} records to {output_file}")