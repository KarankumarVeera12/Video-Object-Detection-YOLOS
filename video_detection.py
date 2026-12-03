import cv2
from PIL import Image
from transformers import pipeline
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from collections import defaultdict
from pathlib import Path

# ==========================================
# 1. LOAD YOLOS MODEL
# ==========================================

print("Loading YOLOS model...")

detector = pipeline(
    "object-detection",
    model="hustvl/yolos-tiny"
)

print("Model loaded successfully!")


# ==========================================
# 2. INPUT AND OUTPUT PATHS
# ==========================================

input_video = "video/14806068_2160_3840_32fps.mp4"

output_video = "detected_video.mp4"
output_excel = "detection_report.xlsx"

frames_folder = Path("detected_frames")
frames_folder.mkdir(exist_ok=True)


# ==========================================
# 3. FRAME LIMIT
# ==========================================

frame_limit = 50
frame_number = 0

# Store object confidence scores
object_summary = defaultdict(list)


# ==========================================
# 4. OPEN VIDEO
# ==========================================

cap = cv2.VideoCapture(input_video)

if not cap.isOpened():
    print("Error: Unable to open video")
    exit()

print("Video opened successfully!")


# ==========================================
# 5. GET VIDEO PROPERTIES
# ==========================================

fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("FPS:", fps)
print("Width:", width)
print("Height:", height)
print("Total Video Frames:", total_frames)

# Process at most 50 frames
frames_to_process = min(frame_limit, total_frames)


# ==========================================
# 6. CREATE OUTPUT VIDEO
# ==========================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    output_video,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    print("Error: Unable to create output video")
    cap.release()
    exit()


# ==========================================
# 7. CREATE EXCEL WORKBOOK
# ==========================================

wb = Workbook()

# Detection Details sheet
ws = wb.active
ws.title = "Detection Details"

ws.append([
    "Frame Number",
    "Object",
    "Confidence Score",
    "Confidence Percentage",
    "Xmin",
    "Ymin",
    "Xmax",
    "Ymax"
])


# ==========================================
# 8. PROCESS VIDEO FRAME BY FRAME
# ==========================================

try:

    while frame_number < frames_to_process:

        ret, frame = cap.read()

        if not ret:
            print("Video ended!")
            break

        frame_number += 1

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Convert frame into PIL Image
        frame_image = Image.fromarray(frame_rgb)

        # Perform object detection
        results = detector(frame_image)

        print(
            f"Frame {frame_number}/{frames_to_process} | "
            f"Objects detected: {len(results)}"
        )

        # ==================================
        # 9. PROCESS EACH DETECTED OBJECT
        # ==================================

        for result in results:

            # Extract bounding box
            box = result["box"]

            xmin = int(box["xmin"])
            ymin = int(box["ymin"])
            xmax = int(box["xmax"])
            ymax = int(box["ymax"])

            # Keep coordinates inside frame
            xmin = max(0, min(xmin, width - 1))
            ymin = max(0, min(ymin, height - 1))
            xmax = max(0, min(xmax, width - 1))
            ymax = max(0, min(ymax, height - 1))

            # Extract object details
            label = result["label"]
            confidence = float(result["score"])

            # ==================================
            # 10. DRAW BOUNDING BOX
            # ==================================

            cv2.rectangle(
                frame,
                (xmin, ymin),
                (xmax, ymax),
                (0, 255, 0),
                2
            )

            text = f"{label}: {confidence * 100:.2f}%"

            cv2.putText(
                frame,
                text,
                (xmin, max(ymin - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # ==================================
            # 11. INSERT DETECTION INTO EXCEL
            # ==================================

            ws.append([
                frame_number,
                label,
                round(confidence, 4),
                round(confidence * 100, 2),
                xmin,
                ymin,
                xmax,
                ymax
            ])

            # Store confidence for summary
            object_summary[label].append(confidence)

        # ==================================
        # 12. SAVE DETECTED FRAME IMAGES
        # ==================================

        if results and frame_number % 10 == 0:

            image_path = (
                frames_folder /
                f"frame_{frame_number}.jpg"
            )

            cv2.imwrite(str(image_path), frame)

        # ==================================
        # 13. SAVE PROCESSED VIDEO FRAME
        # ==================================

        out.write(frame)

        # Display processed video
        cv2.imshow(
            "YOLOS Object Detection",
            frame
        )

        # Stop if Q is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Stopped by user.")
            break


finally:

    # ======================================
    # 14. RELEASE VIDEO RESOURCES
    # ======================================

    cap.release()
    out.release()
    cv2.destroyAllWindows()


# ==========================================
# 15. CREATE OBJECT SUMMARY SHEET
# ==========================================

summary_ws = wb.create_sheet("Object Summary")

summary_ws.append([
    "Object",
    "Total Detections",
    "Average Confidence",
    "Average Confidence Percentage"
])

for label, scores in object_summary.items():

    total_detections = len(scores)

    average_confidence = sum(scores) / total_detections

    summary_ws.append([
        label,
        total_detections,
        round(average_confidence, 4),
        round(average_confidence * 100, 2)
    ])


# ==========================================
# 16. FORMAT EXCEL
# ==========================================

for sheet in wb.worksheets:

    for cell in sheet[1]:

        cell.font = Font(
            bold=True,
            color="FFFFFF"
        )

        cell.fill = PatternFill(
            start_color="1F4E78",
            end_color="1F4E78",
            fill_type="solid"
        )

        cell.alignment = Alignment(
            horizontal="center"
        )

    for column in sheet.columns:

        max_length = 0
        column_letter = column[0].column_letter

        for cell in column:

            if cell.value is not None:
                max_length = max(
                    max_length,
                    len(str(cell.value))
                )

        sheet.column_dimensions[column_letter].width = max_length + 4

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions


# ==========================================
# 17. SAVE EXCEL REPORT
# ==========================================

wb.save(output_excel)


# ==========================================
# 18. FINAL OUTPUT
# ==========================================

total_detections = sum(
    len(scores) for scores in object_summary.values()
)

print("\n========== PROJECT COMPLETED ==========")

print("Processed Video:", output_video)
print("Excel Report:", output_excel)
print("Detected Images Folder:", frames_folder)

print("Frames Processed:", frame_number)
print("Total Object Detections:", total_detections)

print("\nObject Summary:")

for label, scores in object_summary.items():

    print(
        f"{label}: {len(scores)} detections"
    )

print("=======================================")
