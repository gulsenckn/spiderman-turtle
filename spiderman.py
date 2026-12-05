import cv2
import turtle
import time

IMAGE = "spiderman.png"
img = cv2.imread(IMAGE)

if img is None:
    print("Image not found!")
    exit()

# Resize
height = 700
ratio = height / img.shape[0]
width = int(img.shape[1] * ratio)
img = cv2.resize(img, (width, height))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
contours, _ = cv2.findContours(
    thresh,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_NONE
)

# Filter out tiny noise contours (small specks, antialiasing artifacts)
contours = [c for c in contours if cv2.contourArea(c) > 15]

# Draw the biggest shapes first (usually the main silhouette)
contours = sorted(contours, key=cv2.contourArea, reverse=True)

screen = turtle.Screen()
screen.bgcolor("white")
screen.setup(width=800, height=575)
screen.tracer(0)   # we refresh the screen manually

pen = turtle.Turtle()
pen.hideturtle()
pen.color("black")
pen.pensize(1)

scale = 0.8

# ---- Timing settings ----
TARGET_SECONDS = 20   # total drawing time (seconds)
FPS = 30              # how many times per second the screen is refreshed

total_points = sum(len(c) for c in contours)
UPDATE_EVERY = max(1, total_points // (TARGET_SECONDS * FPS))


def map_point(px, py):
    # Convert image pixel coords -> turtle coords (centered, y-flipped)
    tx = (px - width / 2) * scale
    ty = (height / 2 - py) * scale  # image Y grows down, turtle Y grows up
    return tx, ty


point_counter = 0
start = time.perf_counter()

for contour in contours:
    points = contour.reshape(-1, 2)  # array of (x, y) pixel coordinates

    if len(points) < 2:
        continue

    x0, y0 = map_point(points[0][0], points[0][1])
    pen.penup()
    pen.goto(x0, y0)
    pen.pendown()
    pen.begin_fill()

    for px, py in points[1:]:
        x, y = map_point(px, py)
        pen.goto(x, y)

        point_counter += 1
        if point_counter % UPDATE_EVERY == 0:
            screen.update()

            # Compare the time that has passed with the time that should have passed
            expected = point_counter / total_points * TARGET_SECONDS
            elapsed = time.perf_counter() - start
            if elapsed < expected:
                time.sleep(expected - elapsed)

    pen.goto(x0, y0)  # close the shape
    pen.end_fill()
    screen.update()  # make sure this contour's fill is shown

turtle.done()