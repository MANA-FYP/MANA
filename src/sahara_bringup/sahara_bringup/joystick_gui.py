"""Small control panel for SAHARA: the two joystick axes from the SOLIDWORKS model, mode buttons
and keyboard driving (arrow keys or W/A/S/D while the window has focus)."""
import threading
import tkinter as tk

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Vector3
from std_msgs.msg import String


class GuiNode(Node):
    def __init__(self):
        super().__init__("sahara_joystick_gui")
        self.joy_pub = self.create_publisher(Vector3, "/sahara/joystick", 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.status = "waiting for /sahara/status ..."
        self.create_subscription(String, "/sahara/status", self.on_status, 10)

    def on_status(self, msg):
        self.status = msg.data


def main():
    rclpy.init()
    node = GuiNode()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    root = tk.Tk()
    root.title("SAHARA control")
    root.configure(padx=12, pady=10)
    font = ("DejaVu Sans", 10)

    status = tk.StringVar(value=node.status)
    tk.Label(root, textvariable=status, font=("DejaVu Sans Mono", 11, "bold"), fg="#1f4e9c").grid(row=0, column=0, columnspan=5, pady=(0, 8))

    fwd = tk.DoubleVar(value=0.0); side = tk.DoubleVar(value=0.0)

    def send_joy(*_):
        node.joy_pub.publish(Vector3(x=float(fwd.get()), y=float(side.get()), z=0.0))

    tk.Label(root, text="Joystick_Forward  (+ stand / - recline)", font=font).grid(row=1, column=0, columnspan=5, sticky="w")
    tk.Scale(root, from_=-30, to=30, orient="horizontal", length=420, resolution=1, variable=fwd,
             command=send_joy).grid(row=2, column=0, columnspan=5)
    tk.Label(root, text="Joystick_Side  (+ stair climbing / - fold)", font=font).grid(row=3, column=0, columnspan=5, sticky="w")
    tk.Scale(root, from_=-30, to=30, orient="horizontal", length=420, resolution=1, variable=side,
             command=send_joy).grid(row=4, column=0, columnspan=5)

    def preset(f, s):
        fwd.set(f); side.set(s); send_joy()

    for i, (name, f, s) in enumerate((("Drive", 0, 0), ("Stand", 30, 0), ("Recline", -30, 0), ("Stair", 0, 30), ("Fold", 0, -30))):
        tk.Button(root, text=name, width=8, font=font, command=lambda f=f, s=s: preset(f, s)).grid(row=5, column=i, pady=6)

    tk.Label(root, text="Drive: arrow keys or W/A/S/D (hold).  Space = stop.", font=font).grid(row=6, column=0, columnspan=5, pady=(8, 0))
    speed = tk.DoubleVar(value=0.5)
    tk.Label(root, text="speed [m/s]", font=font).grid(row=7, column=0, sticky="e")
    tk.Scale(root, from_=0.05, to=1.0, resolution=0.05, orient="horizontal", length=300, variable=speed).grid(row=7, column=1, columnspan=4, sticky="w")

    held = set()
    keymap = {"Up": (1, 0), "w": (1, 0), "Down": (-1, 0), "s": (-1, 0), "Left": (0, 1), "a": (0, 1), "Right": (0, -1), "d": (0, -1)}
    root.bind("<KeyPress>", lambda e: held.add(e.keysym) if e.keysym in keymap else (held.clear() if e.keysym == "space" else None))
    root.bind("<KeyRelease>", lambda e: held.discard(e.keysym))

    def loop():
        v = sum(keymap[k][0] for k in held); w = sum(keymap[k][1] for k in held)
        tw = Twist(); tw.linear.x = float(max(-1, min(1, v)) * speed.get()); tw.angular.z = float(max(-1, min(1, w)) * 1.0)
        node.cmd_pub.publish(tw)
        status.set(node.status)
        root.after(50, loop)

    root.after(200, send_joy)
    root.after(50, loop)
    root.mainloop()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
