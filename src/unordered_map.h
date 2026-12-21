#pragma once
#define bucket_size 101

// =============================== ** Unordered Map Class ** =======================================
template<class A,class B> 
class unordered_map{

    // Node class for LinkedList
    public:
    class Node{
        public:

        A key;
        B val;
        Node* right;

        Node(){

        }
        
        Node(A k,B v){
            this->key=k;
            this->val=v;
            this->right=nullptr;
        }
    };

    Node** arr;

    unordered_map(){
        arr = new Node*[bucket_size]();
    }

    unordered_map(const unordered_map&) = delete;
    unordered_map& operator=(const unordered_map&) = delete;

    ~unordered_map(){
        for(int i = 0; i < bucket_size; ++i){
            Node* node = arr[i];
            while(node != nullptr){
                Node* next = node->right;
                delete node;
                node = next;
            }
        }
        delete[] arr;
    }

    void clear(){
        for(int i = 0; i < bucket_size; ++i){
            Node* node = arr[i];
            while(node != nullptr){
                Node* next = node->right;
                delete node;
                node = next;
            }
            arr[i] = nullptr;
        }
    }

    // hash function for integer
    int hashF(int key) const{
        return key%bucket_size;
    }

    // hash function for float
    int hashF(float key) const{
        int temp = (int) key;
        return temp%bucket_size;
    }

    // hash function for double
    int hashF(double key) const{
        int temp = (int) key;
        return temp%bucket_size;
    }

    // hash function for char
    int hashF(char key) const{
        int temp = (unsigned char)key;
        return temp%bucket_size;
    }

    // hash function for string
    

    // Inserting 'v' in key 'k' in unordered_map
    void insert(A k,B v){
        int hashVal = this->hashF(k);
        if(arr[hashVal]==nullptr){
            Node* n =new Node(k,v);
            arr[hashVal]=n;
        }else{
            Node* temp = arr[hashVal];
            while(temp->right!=nullptr){
                if(temp->key==k){
                    temp->val=v;
                    return;
                }
                temp = temp->right;
            }
            if(temp->key==k){
                temp->val=v;
                return;
            }
            Node* n = new Node(k,v);
            temp->right=n;
        }
    }

    // Remove key from unordered_map
    void erase(A k){
        int hashVal = this->hashF(k);
        if(arr[hashVal]==nullptr){
            return;
        }
        if(arr[hashVal]->key==k){
            Node* removed = arr[hashVal];
            arr[hashVal] = removed->right;
            delete removed;
            return;
        }
        Node* temp = arr[hashVal];
        while(temp->right!=nullptr && temp->right->key!=k){
            temp=temp->right;
        }
        if(temp->right==nullptr){
            return;
        }
        Node* n = temp->right;
        temp->right = n->right;
        n->right=nullptr;
        delete n;
    }

    // check if key exists or not
    bool find(A k) const{
        int hashVal = this->hashF(k);
        if(arr[hashVal]==nullptr){
            return false;
        }
        Node* temp = arr[hashVal];
        while(temp!=nullptr){
            if(temp->key==k){
                return true;
            }
            temp=temp->right;
        }
        return false;
        
    }

    // Get the value corresponding to a particular key.
    B operator[](A k) const{
        int hashVal=this->hashF(k);
        Node* p = arr[hashVal];
        while(p!=nullptr){
            if(p->key==k) return p->val;
            p=p->right;  
        }
        B df = B();
        return df;
    }


    

};