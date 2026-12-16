#ifndef KEYBOARD_HPP
#define KEYBOARD_HPP

// 进程暂停time_s秒
void HvSleep(double time_s);
// 清空输入缓冲
void clearInputs();
// 获取首个键盘输入，后续内容可选清空，无输入返回 -1
int readKey(bool clear=false);
// 判断字母x是否被按下
bool isKeyPressed(char x);
// 等待按下下一个按键
int waitNextKey();
// 等待按下字母x
void waitForKey(char x);

#endif //KEYBOARD_HPP