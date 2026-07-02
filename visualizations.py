import matplotlib.pyplot as plt

# =========================================================
# DATA
# =========================================================

past_data = {
    "Daily Political Discussions/Current Affairs": 62,
    "Anti-Communism": 44,
    "Fascist Ideological Promotion": 32,
    "Versailles System/Border Disputes": 17,
    "Economic Discourse": 15,
    "Movement Organization": 12,
    "The Fiume Question": 9,
    "The Great War": 7,
    "South Tyrol": 5,
    "The Risorgimento": 5,
    "Populist Expansionism": 1,
    "Anti-Liberalism": 3,
    "Ancient History": 1
}

future_data = {
    "Daily Political Discussions/Current Affairs": 32,
    "Populist Expansionism": 24,
    "Fascist Ideological Promotion": 22,
    "Anti-Communism": 11,
    "Movement Organization": 11,
    "The Fiume Question": 10,
    "Advocating for Political Violence": 8,
    "Economic Discourse": 7,
    "Versailles System/Border Disputes": 4,
    "Pro-War Advocacy": 3
}

# =========================================================
# FUNCTION
# =========================================================

def autopct_threshold(threshold=2.3):
    """
    Show percentages only if >= threshold.
    """
    def inner_autopct(pct):
        return f'{pct:.1f}%' if pct >= threshold else ''
    return inner_autopct


def create_pie_chart(data, title, output_file):
    labels = list(data.keys())
    values = list(data.values())

    total = sum(values)

    # Legend labels with percentages
    legend_labels = [
        f"{label} ({value / total * 100:.1f}%)"
        for label, value in zip(labels, values)
    ]

    fig, ax = plt.subplots(figsize=(12, 10))

    wedges, texts, autotexts = ax.pie(
        values,
        startangle=140,
        autopct=autopct_threshold(2.3),
        pctdistance=0.78,
        textprops={'fontsize': 10}
    )

    ax.set_title(title, fontsize=16, pad=20)

    ax.legend(
        wedges,
        legend_labels,
        title="Categories",
        loc="center left",
        bbox_to_anchor=(1, 0.5),
        fontsize=10
    )

    plt.tight_layout()

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()


# =========================================================
# GENERATE CHARTS
# =========================================================

create_pie_chart(
    past_data,
    "Figure 1: PAST Labels",
    "past_labels_pie_chart.png"
)

create_pie_chart(
    future_data,
    "Figure 2: FUTURE Labels",
    "future_labels_pie_chart.png"
)

print("Pie charts saved successfully.")