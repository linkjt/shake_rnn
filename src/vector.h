#pragma once
#include <ti/screen.h>
template <typename T>
class vector{
    T* arr;
    int capacity;
    int current;
public:
    vector() {
        arr = new T[1];
        capacity = 1;
        current = 0;
    }
    template <int N>
    vector(const T (&array)[N]) {
        current = N;
        capacity = 1;
        while (capacity < current) capacity <<= 1;
        arr = new T[capacity];
        for (int i = 0; i < current; ++i) {
            arr[i] = array[i];
        }
    }
    vector(const vector& other) {
        capacity = other.capacity;
        current = other.current;
        arr = new T[capacity];
        for (int i = 0; i < current; i++) {
            arr[i] = other.arr[i];
        }
    }
    vector(int size, T data){
        current = size;
        capacity = 1;
        while(capacity < current) capacity <<= 1;
        arr = new T[capacity];
        for(int i =0; i<current;i++){
            arr[i] = data;
        }
        
    }
    vector(int size){
        current = size;
        capacity = 1;
        while(capacity < current) capacity <<= 1;
        arr = new T[capacity]();
    }
    ~vector(){
        delete[] arr;
    }
    void clear(){
        delete[] arr;
        arr = nullptr;
        capacity = 0;
        current = 0;
    }
    void push(T data){
        if (current == capacity){
            int new_capacity = capacity == 0 ? 1 : 2 * capacity;
            T* temp = new T[new_capacity];
            for(int i=0; i<current;i++){
                temp[i] =arr[i];
            }
            delete[] arr;
            arr = temp;
            capacity = new_capacity;
        }
        arr[current] = data;
        current++;
    }
    T* getarr() const{
        return arr;
    }
    void put(T data, int index){
        if(index < 0 || index >= current){
            return;
        }
        arr[index] = data;
    }
    void push(T data, int index){
        if(index < 0 || index > current){
            return;
        }
        if(current == capacity){
            push(data);
            return;
        }
        for(int i = current; i>index; i--){
            arr[i] = arr[i-1];
        }
        arr[index] = data;
        current++;
    }
    T get(int index) const {
        if (index >= 0 && index < current) {
            return arr[index];
        }
        return T();
    }

    
    void pop(){
        if (current>0){
            current--;
        }
    }
    int size() const {
        return current;
    }

    int getcapacity() const {
        return capacity;
    }

    void print() const {
        for (int i = 0; i < current; i++) {
            os_PutStrFull(arr[i]);
        }
    }

    bool empty() const {
        return current == 0;
    }

    
    T* begin() { return arr; }
    T* end() { return arr ? arr + current : arr; }

    
    const T* begin() const { return arr; }
    const T* end() const { return arr ? arr + current : arr; }

    T& operator[](int index) {
        return arr[index];
    }

    
    const T& operator[](int index) const {
        return arr[index];
    }

    
    vector<T>& operator=(const vector<T>& other) {
        if (this != &other) {
            delete[] arr;
            capacity = other.capacity;
            current = other.current;
            arr = new T[capacity];
            for (int i = 0; i < current; ++i) {
                arr[i] = other.arr[i];
            }
        }
        return *this;
    }

    vector<T>& operator=(vector<T>&& other) noexcept {
        if (this != &other) {
            delete[] arr;
            arr = other.arr;
            capacity = other.capacity;
            current = other.current;
            other.arr = nullptr;
            other.capacity = 0;
            other.current = 0;
        }
        return *this;
    }



};
