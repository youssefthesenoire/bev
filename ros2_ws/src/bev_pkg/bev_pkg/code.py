from rclpy.lifecycle import LifecycleNode
from rclpy.lifecycle import TransitionCallbackReturn
import rclpy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np

class bev(LifecycleNode):
    def __init__(self):
        super().__init__('bev')
        self.bridge = CvBridge()
        self.front_img = None
        self.left_img = None
        self.right_img = None
        self.declare_parameter('front_src', [200.0,480.0, 440.0,480.0, 380.0,100.0, 260.0,100.0])
        self.declare_parameter('left_src',  [100.0,480.0, 300.0,480.0, 280.0,100.0, 120.0,100.0])
        self.declare_parameter('right_src', [340.0,480.0, 540.0,480.0, 520.0,100.0, 360.0,100.0])
        self.declare_parameter('dst', [200.0,600.0, 400.0,600.0, 400.0,0.0, 200.0,0.0])
        self.declare_parameter('left_offset_x', 0)
        self.declare_parameter('right_offset_x', 0)
        self.declare_parameter('front_offset_x', 0)
        self.declare_parameter('canvas_size', 800)
    def on_configure(self, state):
        return TransitionCallbackReturn.SUCCESS
    def on_activate(self, state):
        self.sub_front = self.create_subscription(Image, '/front_mask', self.front_cb, 10)
        self.sub_left = self.create_subscription(Image, '/left_mask', self.left_cb, 10)
        self.sub_right = self.create_subscription(Image, '/right_mask', self.right_cb, 10)
        self.pub = self.create_publisher(Image, '/bev_mask', 10)
        self.pub.on_activate()
        return TransitionCallbackReturn.SUCCESS
    def on_deactivate(self, state):
        self.destroy_subscription(self.sub_front)
        self.destroy_subscription(self.sub_left)
        self.destroy_subscription(self.sub_right)
        cv2.destroyAllWindows()
        return TransitionCallbackReturn.SUCCESS
    def get_H(self, src_param):
        src = np.float32(src_param).reshape(4, 2)
        dst = np.float32(self.get_parameter('dst').value).reshape(4, 2)
        return cv2.getPerspectiveTransform(src, dst)
    def front_cb(self, msg):
        self.front_img = self.bridge.imgmsg_to_cv2(msg, 'mono8')
        self.process()
    def left_cb(self, msg):
        self.left_img = self.bridge.imgmsg_to_cv2(msg, 'mono8')
        self.process()
    def right_cb(self, msg):
        self.right_img = self.bridge.imgmsg_to_cv2(msg, 'mono8')
        self.process()
    def apply_offset(self, img, shift_x):
        return np.roll(img, shift=shift_x, axis=1)
    def process(self):
        if self.front_img is None or self.left_img is None or self.right_img is None:
            return
        size = self.get_parameter('canvas_size').value
        canvas = np.zeros((size, size), dtype=np.uint8)
        Hf = self.get_H(self.get_parameter('front_src').value)
        Hl = self.get_H(self.get_parameter('left_src').value)
        Hr = self.get_H(self.get_parameter('right_src').value)
        bev_front = cv2.warpPerspective(self.front_img, Hf, (size, size))
        bev_left = cv2.warpPerspective(self.left_img, Hl, (size, size))
        bev_right = cv2.warpPerspective(self.right_img, Hr, (size, size))
        bev_front = self.apply_offset(bev_front, self.get_parameter('front_offset_x').value)
        bev_left = self.apply_offset(bev_left, self.get_parameter('left_offset_x').value)
        bev_right = self.apply_offset(bev_right, self.get_parameter('right_offset_x').value)
        canvas = np.maximum(canvas, bev_front)
        canvas = np.maximum(canvas, bev_left)
        canvas = np.maximum(canvas, bev_right)
        _, canvas = cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY)
        bev_msg = self.bridge.cv2_to_imgmsg(canvas, encoding='mono8')
        bev_msg.header.stamp = self.get_clock().now().to_msg()
        bev_msg.header.frame_id = "base_link"
        self.pub.publish(bev_msg)
        cv2.imshow("merged bev", canvas)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = bev()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()