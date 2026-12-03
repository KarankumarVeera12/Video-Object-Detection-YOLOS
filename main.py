
from transformers import pipeline
from PIL import Image, ImageDraw
from openpyxl import Workbook
from collections import Counter

# --------------------------------
# 1. Load Hugging Face Model
# --------------------------------

detector = pipeline(
    "object-detection",
    model="facebook/detr-resnet-50"
)

print("YOLOS model loaded successfully!")


# --------------------------------
# 2. Load Input Image
# --------------------------------

image = Image.open("traffic.jpg").convert("RGB")

results = detector(image)

print("\nObject detection completed!")


# --------------------------------
# 3. Initialize Variables
# --------------------------------

draw = ImageDraw.Draw(image)

detection_data = []


# --------------------------------
# 4. Process Detection Results
# --------------------------------

for result in results:

    label = result["label"]
    score = result["score"]

    box = result["box"]

    xmin = box["xmin"]
    ymin = box["ymin"]
    xmax = box["xmax"]
    ymax = box["ymax"]

    # Confidence threshold
    if score < 0.5:
        continue

    # Store detection information
    detection_data.append({
        "Object Name": label,
        "Confidence Score": round(score * 100, 2)
    })

    # Draw bounding box
    draw.rectangle(
        [xmin, ymin, xmax, ymax],
        outline="red",
        width=3
    )

    # Display object name and confidence
    text = f"{label} {score:.2%}"

    draw.text(
        (xmin, max(0, ymin - 20)),
        text,
        fill="yellow"
    )


# --------------------------------
# 5. Display Detection Report
# --------------------------------

print("\n========== TRAFFIC DETECTION REPORT ==========")

object_counts = Counter(
    item["Object Name"] for item in detection_data
)

print("\nObject Counts:")

for label, count in object_counts.items():
    print(f"{label}: {count}")

print("\nIndividual Confidence Scores:")

for index, item in enumerate(detection_data, start=1):

    print(
        f"{index}. {item['Object Name']} - "
        f"{item['Confidence Score']}%"
    )

print("\nTotal Objects Detected:", len(detection_data))


# --------------------------------
# 6. Create Excel Workbook
# --------------------------------

workbook = Workbook()


# Sheet 1: Detection Details

sheet1 = workbook.active
sheet1.title = "Detection Details"

sheet1.append([
    "S.No",
    "Object Name",
    "Confidence Score (%)"
])

for index, item in enumerate(detection_data, start=1):

    sheet1.append([
        index,
        item["Object Name"],
        item["Confidence Score"]
    ])


# Sheet 2: Object Summary

sheet2 = workbook.create_sheet("Object Summary")

sheet2.append([
    "Object Name",
    "Total Count"
])

for label, count in object_counts.items():

    sheet2.append([
        label,
        count
    ])


# --------------------------------
# 7. Save Excel File
# --------------------------------

workbook.save("traffic_detection.xlsx")

print("\nExcel file generated successfully!")


# --------------------------------
# 8. Save Detection Image
# --------------------------------

image.save("detected_output.jpg")

print("Detection image saved successfully!")