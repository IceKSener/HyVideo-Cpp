#include "utils/Keyboard.hpp"

#include <cctype>

#ifdef _WIN32
#include <windows.h>
#include <conio.h>
#else // Linux
#include <unistd.h>
#include <termios.h>
#include <stdlib.h>
#endif

#include "GlobalConfig.hpp"

using namespace std;

void HvSleep(double time_s) {
#ifdef _WIN32
    Sleep(time_s*1000);
#else // Linux
    usleep(time_s*1000000);
#endif
}

#ifdef _WIN32
void clearInputs() {
    while (_kbhit())
        _getch();
}
int read_key() {
    int key = -1;
    if (_kbhit()) {
        key = _getch();
        clearInputs();
    }
    return key;
}
#else // Linux
static struct {
    termios settings;
    bool saved;
} _tmStatus = { {}, false };

// 恢复终端状态
void restoreTerminalSettings() {
    if (_tmStatus.saved) {
        tcsetattr(STDIN_FILENO, TCSANOW, &_tmStatus.settings);
        _tmStatus.saved = false;
    }
}

// 设置终端非堵塞
void enableNonBlockingInput() {
    if (_tmStatus.saved || !isatty(STDIN_FILENO)) {
        return;
    }

    termios settings{};
    if (tcgetattr(STDIN_FILENO, &_tmStatus.settings) != 0) {
        return;
    }

    settings = _tmStatus.settings;
    settings.c_lflag &= ~(ICANON | ECHO);
    settings.c_cc[VMIN] = 0;
    settings.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &settings) == 0) {
        _tmStatus.saved = true;
        atexit(restoreTerminalSettings);
    }
}

void clearInputs() {
    enableNonBlockingInput();
    static char buffer[32];
    int n;
    while ((n=read(STDIN_FILENO, buffer, sizeof(buffer))) > 0);
}

int read_key() {
    enableNonBlockingInput();
    char ch;
    int n = read(STDIN_FILENO, &ch, 1);
    clearInputs();
    return n==0 ? -1 : ch;
}
#endif

bool isKeyPressed(char x) {
    int key = read_key();
    // 确保大小写适配
    return key!=-1 && tolower((int)x)==tolower(key);
}

void waitForKey(char key) {
    while (!GlobalConfig.interrupted && tolower(read_key())!=tolower((int)key)) {
        HvSleep(0.25);
    }
}