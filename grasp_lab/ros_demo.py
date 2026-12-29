"""One ROS-controlled trial. Use simulation time and score only Gazebo feedback."""

import json, time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ament_index_python.packages import get_package_share_directory
from std_msgs.msg import Float64, String
from sensor_msgs.msg import Image, JointState
from tf2_msgs.msg import TFMessage
from .motion import command
from .vision import observe, predict, scene
from .world import AXES


class Demo(Node):
    def __init__(self):
        super().__init__("grasp_demo")
        self.seed = self.declare_parameter("seed", 10081).value
        self.domain = self.declare_parameter("domain", "target").value
        self.method = self.declare_parameter("method", "random").value
        self.path = self.declare_parameter("weights", "").value or str(
            Path(get_package_share_directory("grasp_lab")) / "weights.json"
        )
        im, _ = observe(scene(self.seed, self.domain))
        self.image = Image(
            height=im.shape[0],
            width=im.shape[1],
            encoding="32FC4",
            step=im.shape[1] * 16,
            data=im.astype("<f4").tobytes(),
        )
        self.goal = predict(
            im, np.array(json.loads(Path(self.path).read_text())[self.method])
        )
        self.cam = self.create_publisher(Image, "/grasp/input", 1)
        self.out = self.create_publisher(String, "/grasp/result", 1)
        self.cmd = [self.create_publisher(Float64, "/grasp/cmd/" + j, 1) for j in AXES]
        self.start = None
        self.samples = []
        self.joints = {}
        self.z = None
        self.done = False
        self.travel = 0.0
        self.create_subscription(
            JointState, "/grasp/joints", self.on_joint, qos_profile_sensor_data
        )
        self.create_subscription(
            TFMessage,
            "/world/lab/dynamic_pose/info",
            self.on_pose,
            qos_profile_sensor_data,
        )
        self.create_timer(0.01, self.tick)
        self.get_logger().info(
            f"{self.method} predicted {self.goal}. Waiting for clock, payload and joints."
        )

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_joint(self, msg):
        self.joints = dict(zip(msg.name, msg.position))
        self.travel = max(self.travel, -self.joints.get("z", 0.0))

    def on_pose(self, msg):
        for tf in msg.transforms:
            if tf.child_frame_id.strip("/") == "payload":
                self.z = tf.transform.translation.z
                if self.start is not None and 2.7 <= self.now() - self.start <= 3.21:
                    self.samples.append((self.now() - self.start, self.z))

    def tick(self):
        if self.done:
            return
        now = self.now()
        if self.start is None:
            if (
                not now
                or self.z is None
                or not self.joints
                or not all(p.get_subscription_count() for p in self.cmd)
            ):
                return
            self.start = now + 0.5
        t = now - self.start
        for pub, u in zip(self.cmd, command(t, self.goal)):
            pub.publish(Float64(data=float(u)))
        self.image.header.stamp = self.get_clock().now().to_msg()
        self.cam.publish(self.image)
        if t < 3.25:
            return
        good = (
            len(self.samples) >= 5
            and self.samples[0][0] < 2.81
            and self.samples[-1][0] > 3.1
            and all(b[0] - a[0] < 0.15 for a, b in zip(self.samples, self.samples[1:]))
        )
        if not good:
            raise RuntimeError("No continuous Gazebo pose feedback during hold")
        if self.goal and self.travel < 0.08:
            raise RuntimeError(
                "Gripper did not descend. Inspect /grasp/joints and the command bridge."
            )
        low = min(z for _, z in self.samples) - 0.02
        result = json.dumps(
            dict(
                engine="gazebo",
                method=self.method,
                domain=self.domain,
                seed=self.seed,
                goal=self.goal,
                min_lift_mm=round(1000 * low, 2),
                success=bool(self.goal and low >= 0.075),
            )
        )
        self.out.publish(String(data=result))
        self.get_logger().info("GRASP_RESULT " + result)
        self.done = True


def main():
    rclpy.init()
    node = Demo()
    end = time.monotonic() + 60
    try:
        while rclpy.ok() and not node.done:
            if time.monotonic() > end:
                raise TimeoutError(
                    "Check /clock, /grasp/joints and /world/lab/dynamic_pose/info"
                )
            rclpy.spin_once(node, timeout_sec=0.2)
        if node.done:
            time.sleep(0.3)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
