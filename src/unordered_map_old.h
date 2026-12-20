template<class A,class B> 
class unordered_map{

    // Node class for LinkedList
    public:
    class Node {
        public:
            A key;
            B val;
            Node* right;

            Node() : right(nullptr) {}
            Node(A k, B v) : key(k), val(v), right(nullptr) {}
    };


    unordered_map();

    // hash function for integer
    int hashF(int key);
    

    // hash function for float
    int hashF(float key);

    // hash function for double
    int hashF(double key);

    // hash function for char
    int hashF(char key);

    

    // Inserting 'v' in key 'k' in unordered_map
    void insert(A k,B v);

    // Remove key from unordered_map
    void erase(A k);

    // check if key exists or not
    bool find(A k) const;

    // Get the value corresponding to a particular key.
    B operator[](A k);
    B operator[](A k) const;


};