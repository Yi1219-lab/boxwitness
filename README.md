---
title: KMP Algorithm Visualization

---

# KMP Algorithm Visualization
This program demonstrates the process of KMP string matching using **turtle** package in Python.
## How to use
Execute the python code, you'll see:
```
========== KMP Algorithm Visualization ==========
[ Input Restrictions ]
1. Text length <= 25
2. 0 < Pattern length <= Text length
=================================================

Enter text:
```
Then, enter the text for matching **without spaces** of length less than 25.
<div style="display:block; border-color:blue; border:1px; border-style:solid">
  Note: The spaces in the text will be viewed as a character  for matching.
  </div>
Next, you'll see <br>
<br>

```
Enter pattern:
```

showing up, and enter a **nonempty** pattern with length less than the text.

Then the visualization starts. Click to see the next operation.    
After finishing, simply close the window.
![螢幕擷取畫面 2026-05-15 174024](https://hackmd.io/_uploads/SyjX5v41Ge.gif)
## Informations in the visualization
1. (Text & Pattern)<br>
<font color=#FF0000>Red</font>: Mismatch<br>
<font color=#00FF00>Green</font>: Matched<br>
<font color=#FFFF00>Yellow</font>: Currently processing<br>
2. Pi-array
The value of prefix function $\pi$ in KMP algorithm.
3. Information block
Display current position and operation. Record successful shifts

## Contribution
- Project Manager: 陳意翔
- Frontend: 張容岳、倪永珅、李衡毅
- Backend: 劉柏巖、陳正昕
- Quality Assurance: 謝璨陽

## Python Code
```python
import turtle

CELL = 45

# ===== Layout =====
TEXT_ROW_Y = 280
PATTERN_ROW_Y = 120
LPS_PANEL_TOP_Y = -10
INFO_Y = -220
MAX_LEN = 25

print("========== KMP Algorithm Visualization ==========")
print("[ Input Restrictions ]")
print(f"1. Text length <= {MAX_LEN}")
print("2. 0 < Pattern length <= Text length")
print("=================================================\n")

text = input("Enter text: ")
pattern = input("Enter pattern: ")


if len(text) > MAX_LEN:
    print(f"Text is too long. Maximum length is {MAX_LEN}.")
    exit()

if len(pattern) > len(text):
    print(f"Pattern is too long. Text length is {len(text)}.")
    exit()

if pattern == "":
    print("Pattern cannot be empty.")
    exit()


def get_start_x(length):
    total_width = length * CELL
    return -total_width / 2


def compute_lps(pattern):
    lps = [0] * len(pattern)
    length = 0
    i = 1

    while i < len(pattern):
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1
        else:
            if length != 0:
                length = lps[length - 1]
            else:
                lps[i] = 0
                i += 1

    return lps


def draw_box(t, x, y, content, fill="white"):
    t.penup()
    t.goto(x, y)
    t.setheading(0)
    t.pendown()

    t.fillcolor(fill)
    t.begin_fill()
    for _ in range(4):
        t.forward(CELL)
        t.right(90)
    t.end_fill()

    t.penup()
    t.goto(x + CELL / 2 - 8, y - CELL / 2 - 8)
    t.write(str(content), font=("Arial", 16, "bold"))


def draw_pointer(t, x, y, label):
    """
    x, y 是箭頭底部
    """
    t.penup()
    t.goto(x, y)
    t.setheading(90)
    t.pendown()

    # 箭身
    t.forward(22)

    # 箭頭
    t.left(150)
    t.forward(8)
    t.penup()
    t.backward(8)
    t.right(300)
    t.pendown()
    t.forward(8)

    # label
    t.penup()
    t.goto(x - 5, y - 28)
    t.write(label, font=("Arial", 16, "bold"))


def draw_lps_panel(t, pattern, lps, current_j=None):
    """
    固定顯示 Pattern / LPS Table
    """
    panel_start_x = get_start_x(len(pattern))

    # Panel title
    t.penup()
    t.goto(panel_start_x, LPS_PANEL_TOP_Y)
    t.write("Pattern / Pi-array", font=("Arial", 16, "bold"))

    # Pattern label
    t.penup()
    t.goto(panel_start_x - 95, LPS_PANEL_TOP_Y - 45)
    t.write("Pattern", font=("Arial", 14, "bold"))

    # Pattern row
    for idx, ch in enumerate(pattern):
        fill = "white"
        if current_j is not None and idx == current_j:
            fill = "khaki"
        draw_box(t, panel_start_x + idx * CELL, LPS_PANEL_TOP_Y - 55, ch, fill)

    # LPS label
    t.penup()
    t.goto(panel_start_x - 95, LPS_PANEL_TOP_Y - 105)
    t.write("Pi-array", font=("Arial", 14, "bold"))

    # LPS row
    for idx, val in enumerate(lps):
        fill = "lavender"
        if current_j is not None and idx == current_j:
            fill = "plum"
        draw_box(t, panel_start_x + idx * CELL, LPS_PANEL_TOP_Y - 115, val, fill)


def draw_state(t, text, pattern, lps, i, j, message, valid_shifts,
               matched=False, mismatch=False):
    t.clear()

    start_x = get_start_x(len(text))

    # 避免畫圖時 i 越界
    draw_i = i
    if len(text) > 0 and draw_i >= len(text):
        draw_i = len(text) - 1

    shift = i - j

    # ===== Text block =====
    t.penup()
    t.goto(start_x, TEXT_ROW_Y + 35)
    t.write("Text", font=("Arial", 16, "bold"))

    for idx, ch in enumerate(text):
        color = "white"
        if shift <= idx < draw_i:
            color = "lightgreen"
        elif idx == draw_i:
            if matched:
                color = "lightgreen"
            elif mismatch:
                color = "tomato"
            else:
                color = "khaki"

        draw_box(t, start_x + idx * CELL, TEXT_ROW_Y, ch, color)

    # ===== Current alignment pattern block =====
    t.penup()
    t.goto(start_x, PATTERN_ROW_Y + 35)
    t.write("Pattern (current alignment)", font=("Arial", 16, "bold"))

    for idx, ch in enumerate(pattern):
        color = "white"
        # 2. 保持 Pattern 前面比對成功的綠色
        if idx < j:
            color = "lightgreen"
        elif idx == j:
            if matched:
                color = "lightgreen"
            elif mismatch:
                color = "tomato"
            else:
                color = "khaki"

        draw_box(t, start_x + (shift + idx) * CELL, PATTERN_ROW_Y, ch, color)

    # ===== pointers =====
    if 0 <= draw_i < len(text):
        i_x = start_x + draw_i * CELL + CELL / 2
        i_y = TEXT_ROW_Y - 70
        draw_pointer(t, i_x, i_y, "i")

    if 0 <= j < len(pattern):
        j_x = start_x + (shift + j) * CELL + CELL / 2
        j_y = PATTERN_ROW_Y - 70
        draw_pointer(t, j_x, j_y, "j")

    # ===== LPS panel =====
    highlight_j = j if 0 <= j < len(pattern) else None
    draw_lps_panel(t, pattern, lps, highlight_j)

    # ===== info block =====
    t.penup()
    t.goto(start_x, INFO_Y)
    t.write(f"i = {i}, j = {j}, shift = {shift}", font=("Arial", 16, "normal"))

    t.goto(start_x, INFO_Y - 40)
    t.write(message, font=("Arial", 16, "normal"))

    t.goto(start_x, INFO_Y - 80)
    t.write(f"Valid shifts = {valid_shifts}", font=("Arial", 16, "bold"))

    t.goto(start_x, INFO_Y - 120)
    t.write("Click anywhere to continue", font=("Arial", 14, "normal"))

    screen.update()


def generate_kmp_states(text, pattern):
    lps = compute_lps(pattern)
    states = []
    valid_shifts = []

    i = 0
    j = 0

    states.append((i, j, "Start KMP", valid_shifts.copy(), False, False))

    while i < len(text) and len(text) - i >= len(pattern) - j:
        states.append((i, j, "Compare text[i] with pattern[j]",
                       valid_shifts.copy(), False, False))

        if text[i] == pattern[j]:
            states.append((i, j, "Match! Move both i and j",
                           valid_shifts.copy(), True, False))
            i += 1
            j += 1

            if j == len(pattern):
                found_shift = i - j
                valid_shifts.append(found_shift)

                states.append(
                    (i - 1, j - 1,
                     f"Pattern found! valid shift = {found_shift}",
                     valid_shifts.copy(), True, False)
                )

                j = lps[j - 1]

                states.append(
                    (i - 1, j,
                     f"After found, use Pi-array: j = {j}",
                     valid_shifts.copy(), False, False)
                )

        else:
            states.append((i, j, "Mismatch!",
                           valid_shifts.copy(), False, True))

            if j != 0:
                old_j = j
                j = lps[j - 1]
                states.append(
                    (i, j,
                     f"Use Pi-array: j goes from {old_j} to {j}",
                     valid_shifts.copy(), False, False)
                )
            else:
                i += 1
                # 長度不足的判斷交由迴圈外處理
                if i < len(text):
                    states.append(
                        (i, j, "j is 0, move i forward",
                         valid_shifts.copy(), False, False)
                    )

    # 計算最後畫面要停留在哪個 index
    end_i = i if i < len(text) else len(text) - 1
    if end_i < 0: 
        end_i = 0

    # 統一在迴圈外判斷：如果提早結束是因為剩餘長度不足，顯示提示
    if i < len(text) and len(text) - i < len(pattern) - j:
        states.append(
            (end_i, j,
             "Remaining text is too short. Search finished.",
             valid_shifts.copy(), False, False)
        )

    states.append((end_i, j, "KMP finished!",
                   valid_shifts.copy(), False, False))

    return states, lps


def next_step(x=None, y=None):
    global current_step

    if current_step < len(states):
        i, j, message, valid_shifts, matched, mismatch = states[current_step]
        draw_state(
            t, text, pattern, lps, i, j, message, valid_shifts,
            matched, mismatch
        )
        current_step += 1
    else:
        t.penup()
        start_x = get_start_x(len(text))
        t.goto(start_x, INFO_Y - 160)
        t.write("No more steps.", font=("Arial", 16, "bold"))
        screen.update()


screen = turtle.Screen()
screen.setup(width=1300, height=850)
screen.title("KMP Algorithm Click Animation")
screen.tracer(0)

t = turtle.Turtle()
t.hideturtle()
t.speed(0)

states, lps = generate_kmp_states(text, pattern)
current_step = 0

next_step()
screen.onclick(next_step)

turtle.done()
```