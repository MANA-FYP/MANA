/* Stage 1 stand-in motor controller for MANA's hardware-in-the-loop test (docs/hil-plan.md).
 *
 * UNTESTED SKETCH. It has not been compiled or flashed. Names of the micro-ROS helpers follow the
 * component's int32_publisher example and may need small changes for the version you check out.
 *
 * Receives   /hil/wheels_cmd, /hil/tracks_cmd (Twist)  the host's commands, 20 Hz
 *            /hil/heartbeat (UInt32)                    a counter, 20 Hz, from the PC bridge
 * Sends      /hil/wheels_fb, /hil/tracks_fb (Twist)     the command echoed as "encoder feedback":
 *                                                       zero while the motors are off
 *            /hil/status (Int32)                        0 off, no heartbeat; 1 off, command stale;
 *                                                       2 off, waiting to be re-armed; 3 on.
 *                                                       Published every STATUS_PERIOD_MS from a
 *                                                       timer, whether or not commands arrive.
 * Pin        MOTORS_ON: high only in state 3. Needs an external pull-down, so that a reset or an
 *            unpowered board also means "off".
 *
 * The watchdog is an esp_timer callback, not part of the micro-ROS executor: it keeps running when
 * the agent link or the executor stalls.
 * A sequence number travels in linear.z of the commands and is echoed back unchanged, so the PC
 * can time the round trip without a shared clock. A command whose number is not above the last
 * one accepted on its topic (a replayed or reordered command) is ignored: no echo, and it does not
 * refresh the command timeout. The numbers start again from 1 when the bridge restarts, so the
 * last numbers are forgotten when the watchdog trips. Limit: after a trip an old command still in
 * flight is accepted once (its number is above 0) and refreshes the command timeout; the
 * heartbeat is a separate stream and the re-arm still needs zero commands, so it cannot turn the
 * motors on by itself, but a non-zero one keeps them in the re-arm state. See docs/hil-plan.md.
 */
#include <stdio.h>
#include <string.h>
#include "driver/gpio.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <rcl/rcl.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <rmw_microros/rmw_microros.h>
#include <geometry_msgs/msg/twist.h>
#include <std_msgs/msg/u_int32.h>
#include <std_msgs/msg/int32.h>
#include "uros_network_interfaces.h"

/* GPIO 2 is not a strapping pin of the ESP32-C6 (those are GPIO 4, 5, 8, 9 and 15: they are read at
 * reset, so a pull-down or a driver on them can change how the chip boots). Not GPIO 12 and 13
 * (USB), 16 and 17 (UART0, the console) or 24 to 30 (flash) either. */
#define MOTORS_ON_GPIO GPIO_NUM_2
#define HB_TIMEOUT_US 250000   /* no new heartbeat for this long: motors off. 5 beats at 20 Hz: a gap of
                                  3 lost beats (0.2 s) leaves one beat of margin */
#define CMD_TIMEOUT_US 200000  /* no new command for this long: motors off */
#define REARM_BEATS 5          /* good heartbeats, with zero commands, before motors can come on */
#define WD_PERIOD_US 5000
#define STATUS_PERIOD_MS 50    /* 20 Hz */

enum { OFF_NO_HB = 0, OFF_STALE = 1, OFF_REARM = 2, ON = 3 };

/* The 64-bit stamps are written by the micro-ROS task and read by the watchdog timer task. On a
 * 32-bit core a 64-bit access is two loads or stores, so a read could see half of a new value:
 * both sides go through a spinlock. The 32-bit variables below are single accesses. */
static portMUX_TYPE stamp_mux = portMUX_INITIALIZER_UNLOCKED;
static int64_t last_hb_us, last_cmd_us;
static volatile uint32_t last_hb, good_beats;
static volatile uint32_t last_seq_wheels, last_seq_tracks;  /* highest accepted sequence numbers */
static volatile int state = OFF_NO_HB;
static volatile int cmds_zero;  /* the last accepted wheel and track commands were both zero */
/* wheels_in and tracks_in are the subscription buffers: a rejected (replayed) command overwrites
 * them. The last accepted commands are copied here, and cmds_zero is computed from these. */
static geometry_msgs__msg__Twist wheels_in, tracks_in, wheels_ok, tracks_ok, wheels_fb, tracks_fb;
static std_msgs__msg__UInt32 hb_in;
static std_msgs__msg__Int32 status_out;
static rcl_publisher_t wheels_pub, tracks_pub, status_pub;

static void stamp(int64_t *p) {
  int64_t t = esp_timer_get_time();
  portENTER_CRITICAL(&stamp_mux);
  *p = t;
  portEXIT_CRITICAL(&stamp_mux);
}

static int64_t read_stamp(const int64_t *p) {
  portENTER_CRITICAL(&stamp_mux);
  int64_t t = *p;
  portEXIT_CRITICAL(&stamp_mux);
  return t;
}

static void set_state(int s) {
  state = s;
  if (s == OFF_NO_HB || s == OFF_STALE) last_seq_wheels = last_seq_tracks = 0;
  gpio_set_level(MOTORS_ON_GPIO, s == ON);
}

static int is_zero(const geometry_msgs__msg__Twist *t) {
  return t->linear.x == 0.0 && t->angular.z == 0.0;
}

/* Every 5 ms, on its own timer. A trip is immediate; coming back needs REARM_BEATS good beats. */
static void watchdog(void *arg) {
  int64_t now = esp_timer_get_time();
  int64_t hb_us = read_stamp(&last_hb_us), cmd_us = read_stamp(&last_cmd_us);
  if (now - hb_us > HB_TIMEOUT_US) {
    good_beats = 0;
    if (state != OFF_NO_HB) set_state(OFF_NO_HB);
  } else if (now - cmd_us > CMD_TIMEOUT_US) {
    good_beats = 0;
    if (state != OFF_STALE) set_state(OFF_STALE);
  } else if (state == OFF_NO_HB || state == OFF_STALE) {
    set_state(OFF_REARM);
  } else if (state == OFF_REARM && good_beats >= REARM_BEATS && cmds_zero) {
    set_state(ON);
  }
}

static void on_hb(const void *msg) {
  const std_msgs__msg__UInt32 *m = msg;
  if (m->data != last_hb) good_beats++;  /* a repeated counter is not a beat */
  last_hb = m->data;
  stamp(&last_hb_us);
}

static void echo(const geometry_msgs__msg__Twist *in, geometry_msgs__msg__Twist *out,
                 rcl_publisher_t *pub) {
  *out = *in;  /* keeps linear.z, the sequence number */
  if (state != ON) {
    out->linear.x = 0.0;
    out->angular.z = 0.0;
  }
  rcl_publish(pub, out, NULL);
}

/* A command is new when its number (linear.z) is above the last accepted one. */
static int accept_seq(const geometry_msgs__msg__Twist *t, volatile uint32_t *last) {
  uint32_t seq = (uint32_t)t->linear.z;
  if (seq <= *last) return 0;
  *last = seq;
  return 1;
}

/* Own timer, so the status goes out at a steady rate with or without commands. */
static void on_status_timer(rcl_timer_t *timer, int64_t last_call) {
  (void)last_call;
  if (timer == NULL) return;
  status_out.data = state;
  rcl_publish(&status_pub, &status_out, NULL);
}

static void on_wheels(const void *msg) {
  if (!accept_seq(msg, &last_seq_wheels)) return;
  wheels_ok = *(const geometry_msgs__msg__Twist *)msg;
  cmds_zero = is_zero(&wheels_ok) && is_zero(&tracks_ok);
  stamp(&last_cmd_us);
  echo(&wheels_ok, &wheels_fb, &wheels_pub);
}

static void on_tracks(const void *msg) {
  if (!accept_seq(msg, &last_seq_tracks)) return;
  tracks_ok = *(const geometry_msgs__msg__Twist *)msg;
  cmds_zero = is_zero(&wheels_ok) && is_zero(&tracks_ok);
  stamp(&last_cmd_us);
  echo(&tracks_ok, &tracks_fb, &tracks_pub);
}

static void uros_task(void *arg) {
  rcl_allocator_t alloc = rcl_get_default_allocator();
  rclc_support_t support;
  rcl_init_options_t opts = rcl_get_zero_initialized_init_options();
  rcl_init_options_init(&opts, alloc);
  rmw_init_options_t *rmw = rcl_init_options_get_rmw_init_options(&opts);
  rmw_uros_options_set_udp_address(CONFIG_MICRO_ROS_AGENT_IP, CONFIG_MICRO_ROS_AGENT_PORT, rmw);
  rclc_support_init_with_options(&support, 0, NULL, &opts, &alloc);

  rcl_node_t node;
  rclc_node_init_default(&node, "mana_hil_esp32", "", &support);
  const rosidl_message_type_support_t *tw = ROSIDL_GET_MSG_TYPE_SUPPORT(geometry_msgs, msg, Twist);
  const rosidl_message_type_support_t *u32 = ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, UInt32);
  const rosidl_message_type_support_t *i32 = ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32);
  rclc_publisher_init_default(&wheels_pub, &node, tw, "/hil/wheels_fb");
  rclc_publisher_init_default(&tracks_pub, &node, tw, "/hil/tracks_fb");
  rclc_publisher_init_default(&status_pub, &node, i32, "/hil/status");

  rcl_subscription_t wheels_sub, tracks_sub, hb_sub;
  rclc_subscription_init_default(&wheels_sub, &node, tw, "/hil/wheels_cmd");
  rclc_subscription_init_default(&tracks_sub, &node, tw, "/hil/tracks_cmd");
  rclc_subscription_init_default(&hb_sub, &node, u32, "/hil/heartbeat");

  rclc_executor_t exec;
  rcl_timer_t status_timer;
  rclc_timer_init_default(&status_timer, &support, RCL_MS_TO_NS(STATUS_PERIOD_MS),
                          on_status_timer);  /* signature differs between rclc versions */
  rclc_executor_init(&exec, &support.context, 4, &alloc);
  rclc_executor_add_timer(&exec, &status_timer);
  rclc_executor_add_subscription(&exec, &wheels_sub, &wheels_in, on_wheels, ON_NEW_DATA);
  rclc_executor_add_subscription(&exec, &tracks_sub, &tracks_in, on_tracks, ON_NEW_DATA);
  rclc_executor_add_subscription(&exec, &hb_sub, &hb_in, on_hb, ON_NEW_DATA);
  for (;;) rclc_executor_spin_some(&exec, RCL_MS_TO_NS(2));
}

void app_main(void) {
  gpio_config_t io = {.pin_bit_mask = 1ULL << MOTORS_ON_GPIO, .mode = GPIO_MODE_OUTPUT};
  gpio_config(&io);
  gpio_set_level(MOTORS_ON_GPIO, 0);
  const esp_timer_create_args_t wd = {.callback = watchdog, .name = "watchdog"};
  esp_timer_handle_t t;
  esp_timer_create(&wd, &t);
  esp_timer_start_periodic(t, WD_PERIOD_US);
  ESP_ERROR_CHECK(uros_network_interface_initialize());
  xTaskCreate(uros_task, "uros", 16384, NULL, 5, NULL);
}
