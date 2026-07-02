import re
import pandas as pd

with open("D:/Mussolini revolution paper/1.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

pattern = re.compile(
    r"(?P<title>^[A-Z0-9À-ÖØ-Ý ,.'’\-]+)\n"   # Title in caps
    r"(?P<text>.+?)\n"                       # Article text (non-greedy, multiline)
    r"(?P<author>[A-Z'’\-]+)\n"              # Author surname
    r"(?P<source>Da .+?, N\. \d+,.+?, [IVXLCDM]+)\.",  # Source with Roman numeral
    re.DOTALL | re.MULTILINE
)

articles = []
for match in pattern.finditer(raw_text):
    articles.append({
        "title": match.group("title").strip(),
        "text": match.group("text").strip(),
        "author": match.group("author").strip(),
        "source": match.group("source").strip(),
    })

df = pd.DataFrame(articles)
print(df)

df.to_csv("D:/Mussolini revolution paper/table.csv", index=False)

