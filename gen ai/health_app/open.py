from openpyxl import load_workbook

wb = load_workbook("file.xlsx")
sheet = wb.active

print(sheet["A1"].value)