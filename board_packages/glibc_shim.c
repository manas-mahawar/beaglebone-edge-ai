/* Built against glibc 2.39, run on 2.36: provide the C23 names the new headers emit. */
extern long c_strtol(const char *, char **, int) __asm__("strtol");
extern unsigned long c_strtoul(const char *, char **, int) __asm__("strtoul");
extern long long c_strtoll(const char *, char **, int) __asm__("strtoll");
extern unsigned long long c_strtoull(const char *, char **, int) __asm__("strtoull");
#define H __attribute__((visibility("hidden")))
H long __isoc23_strtol(const char *s, char **e, int b) { return c_strtol(s, e, b); }
H unsigned long __isoc23_strtoul(const char *s, char **e, int b) { return c_strtoul(s, e, b); }
H long long __isoc23_strtoll(const char *s, char **e, int b) { return c_strtoll(s, e, b); }
H unsigned long long __isoc23_strtoull(const char *s, char **e, int b) { return c_strtoull(s, e, b); }
typedef struct __locale_struct *loc;
extern long long c_strtoll_l(const char *, char **, int, loc) __asm__("strtoll_l");
extern unsigned long long c_strtoull_l(const char *, char **, int, loc) __asm__("strtoull_l");
H long long __isoc23_strtoll_l(const char *s, char **e, int b, loc l) { return c_strtoll_l(s, e, b, l); }
H unsigned long long __isoc23_strtoull_l(const char *s, char **e, int b, loc l) { return c_strtoull_l(s, e, b, l); }
/* The pre-2.38 fmodf, and arc4random (glibc 2.36) on top of the getrandom system call. */
extern float old_fmodf(float, float);
__asm__(".symver old_fmodf, fmodf@GLIBC_2.4");
H float fmodf(float x, float y) { return old_fmodf(x, y); }
extern long getrandom(void *, unsigned, unsigned);
H unsigned arc4random(void) { unsigned v = 0; while (getrandom(&v, sizeof v, 0) != sizeof v) {} return v; }
