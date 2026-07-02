import pandas as pd
'''
# =========================================================
# CONFIGURATION
# =========================================================

INPUT_FILE = r"B:\\Articles\\Mussolini time\\Corpus\\italian_temporal_analysis_cleaned_test1.csv"

COLUMN_NAME = "Label"

# =========================================================
# LOAD CSV
# =========================================================

df = pd.read_csv(INPUT_FILE, encoding="utf-8")

# =========================================================
# COUNT LABELS
# =========================================================

label_counts = df[COLUMN_NAME].value_counts()

# =========================================================
# PRINT RESULTS
# =========================================================

print("\nLabel Counts:")
print("=" * 30)

for label, count in label_counts.items():
    print(f"{label}: {count}")

print("=" * 30)
print(f"Total rows: {len(df)}")




# Read the input CSV file
input_file = 'B:\\Articles\\Mussolini time\\Corpus\\italian_temporal_analysis_cleaned_test1.csv'  # Replace with your actual file name
df = pd.read_csv(input_file)

# Extract rows with "Past" label
past_df = df[df['Label'] == 'Past']

# Extract rows with "Future" label
future_df = df[df['Label'] == 'Future']

# Save to separate CSV files
past_df.to_csv('B:\\Articles\\Mussolini time\\Corpus\\past_rows.csv', index=False)
future_df.to_csv('B:\\Articles\\Mussolini time\\Corpus\\future_rows.csv', index=False)

print(f"Extracted {len(past_df)} rows with 'Past' label")
print(f"Extracted {len(future_df)} rows with 'Future' label")
print("Files saved as 'past_rows.csv' and 'future_rows.csv'")
'''

from collections import Counter

# Read the Excel file
input_file = 'B:\\Articles\\Mussolini time\\Corpus\\future_rows.xlsx'  # Replace with your actual file name
df = pd.read_excel(input_file)

# Extract the 'My_Labels' column
labels_column = df['My_Labels']

# Initialize a counter for all labels
label_counter = Counter()

# Process each row
for row in labels_column:
    # Skip empty rows (NaN or empty string)
    if pd.isna(row) or str(row).strip() == '':
        continue
    
    # Convert to string and split by common separators
    # Adjust the separator based on how your labels are separated
    # Common separators: comma, semicolon, space, newline
    row_text = str(row)
    
    # Try splitting by comma first (most common)
    if ',' in row_text:
        labels = [label.strip() for label in row_text.split(',')]
    # If no comma, try semicolon
    elif ';' in row_text:
        labels = [label.strip() for label in row_text.split(';')]
    # If no common separator, try splitting by spaces
    elif ' ' in row_text:
        labels = [label.strip() for label in row_text.split()]
    # Single label
    else:
        labels = [row_text.strip()]
    
    # Count each label
    for label in labels:
        if label:  # Skip empty labels
            label_counter[label] += 1

# Print results
print("Label counts:")
print("-" * 30)
for label, count in label_counter.most_common():
    print(f"{label}: {count}")

# Optional: Save results to a file
#results_df = pd.DataFrame(label_counter.most_common(), columns=['Label', 'Count'])
#results_df.to_csv('label_counts.csv', index=False)
#print(f"\nResults saved to 'label_counts.csv'")

# Print summary
print(f"\nTotal unique labels: {len(label_counter)}")
print(f"Total label instances: {sum(label_counter.values())}")