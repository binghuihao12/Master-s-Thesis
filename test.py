# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2024/4/22 12:03     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : test.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :

class A:
    def __init__(self,value):
        self.value = value

    def func1(self):
        self.value = self.value + 1

    def func2(self):
        print("进入方法2：value-", self.value)
        self.value = self.value + 2
        print("方法2运行：value-", self.value)

    def func3(self):
        print("进入方法3：value-",self.value)
        self.value = self.value + 5
        print("方法3运行：value-", self.value)
        A.func2(self)


if __name__ == '__main__':
    a = A(15)
    a.func3()
    print("调用完方法3：value-", a.value)
    a = [1,2,5,5,4]
    b =  [i for i, x in enumerate(a) if x == 5]
    print(b)
    print("------")
    a = [[1,2],[3,4],[5,6],[7,8],[9,10]]
    b = [1,2,3]
    c = a[b][0]
    print(c)