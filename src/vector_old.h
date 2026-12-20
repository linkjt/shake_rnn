template <typename T>
class vector{
public:
    vector();
    vector(const vector& other);
    vector(int size, T data);
    ~vector();
    

    
    void push(T data);
    void put(T data, int index);
    void push(T data, int index);
    T get(int index) const;
    
    void pop();

    int size() const;
    int getcapacity() const;
    void print() const;
    bool empty() const;
    T* begin();
    T* end();
    T* begin() const;
    T* end() const;
    T& operator[](int index);
    const T& operator[](int index) const;
};
