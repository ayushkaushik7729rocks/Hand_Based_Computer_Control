import pyautogui
import os
import json
import time
from pygame import mixer

with open("config.json") as f:
    config = json.load(f)

mixer.init()
music_file = "music.mp3"

music_playing = False

last_action_time = {}
COOLDOWN = 3  
last_gesture = None
last_gesture_time = 0
COMBO_WINDOW = 2.0  

def perform_action(action_type, action_value):

    global music_playing

    print(f"Executing Action: {action_type} -> {action_value}")

    # if action_type == "keyboard":
    #     pyautogui.press(action_value)
        # return
    if action_type == "keyboard":

        if "+" in action_value:

            keys = action_value.split("+")

            pyautogui.hotkey(*keys)

        else:
            pyautogui.press(action_value)

        return


    if action_type == "system":

        if action_value == "play_music":

            if not music_playing:
                mixer.music.load(music_file)
                mixer.music.play()
                music_playing = True

        elif action_value == "pause_music":

            mixer.music.pause()
            music_playing = False

        elif action_value == "next_tab":

            pyautogui.hotkey("alt", "tab")

        elif action_value == "previous_tab":

            pyautogui.hotkey("alt", "shift", "tab")

        elif action_value == "volume_up":

            pyautogui.press("volumeup")

        elif action_value == "volume_down":

            pyautogui.press("volumedown")

        elif action_value == "play_pause":

            pyautogui.press("space")

        elif action_value == "open_browser":

            os.system("start chrome")

        elif action_value == "close_window":

            pyautogui.hotkey("alt", "f4")

def execute_action(gesture):

    global last_gesture, last_gesture_time

    action = config.get(gesture)

    if action is None:
        return

    action_type = action["type"]
    action_value = action["value"]

    current_time = time.time()

    if last_gesture is not None:

        time_diff = current_time - last_gesture_time

        combo_key = f"{last_gesture}+{gesture}"

        if combo_key in config and time_diff < COMBO_WINDOW:

            combo_action = config[combo_key]

            combo_type = combo_action["type"]
            combo_value = combo_action["value"]

            print(f"Combo Detected: {combo_key}")

            perform_action(combo_type, combo_value)

            last_gesture = None
            return

    if gesture in last_action_time:
        if current_time - last_action_time[gesture] < COOLDOWN:
            return

    last_action_time[gesture] = current_time

    perform_action(action_type, action_value)

    last_gesture = gesture
    last_gesture_time = current_time
