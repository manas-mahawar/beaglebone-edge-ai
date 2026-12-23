/* led_control.c - Blink the four user LEDs from C.
 *
 * Cross-compile on Linux/WSL:  arm-linux-gnueabihf-gcc -Wall -O2 led_control.c -o led_control_arm
 * Or compile on the board:     gcc -Wall -O2 led_control.c -o led_control
 * Run on the board:            ./led_control 5   (add sudo if it says "Permission denied")
 *
 * LED_ROOT overrides /sys/class/leds, which lets you test without a board.
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define LED_COUNT 4

static int write_led(const char *root, int led, const char *file, const char *value)
{
    char path[512];
    snprintf(path, sizeof path, "%s/beaglebone:green:usr%d/%s", root, led, file);

    FILE *f = fopen(path, "w");
    if (!f) {
        perror(path);
        return -1;
    }
    int ok = fputs(value, f) >= 0;
    /* stdio buffers the text, so a refused sysfs write only shows up at fclose. */
    if (fclose(f) != 0 || !ok) {
        perror(path);
        return -1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *root = getenv("LED_ROOT");
    if (!root)
        root = "/sys/class/leds";
    int cycles = argc > 1 ? atoi(argv[1]) : 5;

    /* Take each LED away from its default trigger (heartbeat, SD card, CPU...). */
    for (int led = 0; led < LED_COUNT; led++)
        if (write_led(root, led, "trigger", "none") != 0)
            return 1;

    for (int i = 0; i < cycles * 2; i++) {
        for (int led = 0; led < LED_COUNT; led++)
            if (write_led(root, led, "brightness", i % 2 == 0 ? "1" : "0") != 0)
                return 1;
        usleep(250 * 1000);
    }
    printf("Blinked %d LEDs %d times\n", LED_COUNT, cycles);
    return 0;
}
