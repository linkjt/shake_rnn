#include <cmath>
#include <cstddef>
#include "unordered_map.h"
#include <utility>
#include "vector.h"
#include <ti/screen.h>
#include <sys/util.h>
#include "model_weights.h"
#include <keypadc.h>
#include <cctype>
#include <time.h>
#include <sys/util.h>

using Matrix = vector<vector<double>>;


vector<double> softmax(vector<double>& logits) {
    if (logits.empty()) {
        return {};
    }

    double max_logit = logits[0];
    for (int i = 1; i < logits.size(); ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }

    vector<double> probabilities;
    double sum = 0.0;

    for (int i = 0; i < logits.size(); ++i) {
        probabilities.push(std::exp(logits[i] - max_logit),i);
        sum += probabilities.get(i);
    }

    if (sum == 0.0) {
        os_PutStrLine("Cannot normalize softmax probabilities.");
    }

    for (int i = 0; i <probabilities.size();i++) {
        probabilities[i]/=sum;
    }

    return probabilities;
}

class RNN {
private:
    int vocab_size_;
    int hidden_size_;

    // wxh: hidden_size x vocab_size
    // whh: hidden_size x hidden_size
    // why: vocab_size x hidden_size
    Matrix wxh_;
    Matrix whh_;
    Matrix why_;

    vector<double> bh_;
    vector<double> by_;

    //std::mt19937 rng_{std::random_device{}()};
    
    static vector<double> matrix_vector_product(
        const Matrix& matrix,
        const vector<double>& Vector
    ) {
        vector<double> result(matrix.size(), 0.0);

        for (int row = 0; row < matrix.size(); ++row) {
            for (int col = 0; col < Vector.size(); ++col) {
                result[row] += matrix[row][col] * Vector[col];
            }
        }

        return result;
    }

    void update_hidden(
        int character_index,
        vector<double>& hidden
    ) const {
        vector<double> next_hidden = bh_;

        for (int row = 0; row < hidden_size_; ++row) {
            next_hidden[row] += wxh_[row][character_index];

            for (int col = 0; col < hidden_size_; ++col) {
                next_hidden[row] += whh_[row][col] * hidden[col];
            }

            next_hidden[row] = std::tanh(next_hidden[row]);
        }

        hidden = std::move(next_hidden);
    }

    vector<double> get_logits(const vector<double>& hidden) const {
        vector<double> logits = by_;

        for (int row = 0; row < vocab_size_; ++row) {
            for (int col = 0; col < hidden_size_; ++col) {
                logits[row] += why_[row][col] * hidden[col];
            }
        }

        return logits;
    }

public:
    RNN(int vocab_size, int hidden_size)
        : vocab_size_(vocab_size),
          hidden_size_(hidden_size),
          wxh_(hidden_size, vector<double>(vocab_size, 0.0)),
          whh_(hidden_size, vector<double>(hidden_size, 0.0)),
          why_(vocab_size, vector<double>(hidden_size, 0.0)),
          bh_(hidden_size, 0.0),
          by_(vocab_size, 0.0) {
        if (vocab_size_ == 0 || hidden_size_ == 0) {
            os_PutStrLine("Vocab and hidden sizes must be positive.");
        }
    }

    
    Matrix& wxh() { return wxh_; }
    Matrix& whh() { return whh_; }
    Matrix& why() { return why_; }
    vector<double>& bh() { return bh_; }
    vector<double>& by() { return by_; }

    void generate(
        const vector<char>& seed,
        vector<char>& output,
        int characters_to_generate,
        const unordered_map<char, int>& char_to_index,
        const vector<char>& index_to_char,
        double temperature
    ) {
        if (index_to_char.size() != vocab_size_) {
            os_PutStrLine("Character list does not match vocab size.");
        }
        if (temperature <= 0.0) {
            os_PutStrLine("Temperature must be greater than zero.");
        }

        vector<double> hidden(hidden_size_, 0.0);
        vector<double> logits = by_;

        // Process the seed so the final seed character determines the next-character distribution.
        for (int i = 0; i < seed.size(); i++) {
            char ch = seed[i];
            if (!char_to_index.find(ch)) {
                os_PutStrLine("Seed contains a character not in the vocabulary.");
                return;
            }
            int index = char_to_index[ch];
            if (index < 0 || index >= vocab_size_) {
                os_PutStrLine("Character index is outside the vocabulary.");
                return;
            }

            update_hidden(index, hidden);
            logits = get_logits(hidden);
        }
        
        output = seed;

        for (int n = 0; n < characters_to_generate; ++n) {
            vector<double> scaled_logits = logits;
            for (double& value : scaled_logits) {
                value /= temperature;
            }

            const vector<double> probabilities = softmax(scaled_logits);
            const double random_num = (double)random() / ((double)UINT32_MAX + 1.0);
            double cumulative_weight = 0.0;
            int next_index = 0;
            for (int i = 0; i < probabilities.size(); ++i) {
                cumulative_weight += probabilities[i];
                if (random_num < cumulative_weight) {
                    next_index = i;
                    break;
                }
            }
            
            
            output.push(index_to_char[next_index]);
            
            update_hidden(next_index, hidden);
            logits = get_logits(hidden);
        }

        return;
    }
};



auto load_matrix = [](vector<vector<double>>& mat, const double* src, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mat[r][c] = src[r * cols + c];
        }
    }
};
void pause_ticks(clock_t ticks) {
    clock_t start = clock();
    while ((clock() - start) < ticks) {
        
    }
}
const int CHAT_ROWS = 7;
const int CHAT_COLS = 24;
const int MAX_CHAT_LINES = 32;

void waitForKeyRelease(uint16_t key) {
    while (true) {
        kb_Scan();
        if (!kb_IsDown(key)) {
            return;
        }
    }
}

void appendNumber(char* text, int number) {
    char reversed[12];
    int digits = 0;

    if (number == 0) {
        reversed[digits++] = '0';
    } else {
        while (number > 0) {
            reversed[digits++] = (char)('0' + (number % 10));
            number /= 10;
        }
    }

    int position = 0;
    for (int i = digits - 1; i >= 0; --i) {
        text[position++] = reversed[i];
    }
    text[position] = '\0';
}

int buildChatLines(const vector<char>& history, char lines[MAX_CHAT_LINES][CHAT_COLS]) {
    int line_count = 0;
    int column = 0;

    for (int i = 0; i < MAX_CHAT_LINES; ++i) {
        lines[i][0] = '\0';
    }

    for (int i = 0; i < history.size(); ++i) {
        char ch = history[i];

        if (ch == '\n') {
            lines[line_count][column] = '\0';
            line_count++;
            column = 0;
            if (line_count >= MAX_CHAT_LINES) {
                return line_count;
            }
            continue;
        }

        if (column >= CHAT_COLS - 1) {
            lines[line_count][column] = '\0';
            line_count++;
            column = 0;
            if (line_count >= MAX_CHAT_LINES) {
                return line_count;
            }
        }

        lines[line_count][column++] = ch;
    }

    if (line_count < MAX_CHAT_LINES) {
        lines[line_count][column] = '\0';
        line_count++;
    }
    return line_count;
}

void clearChatFooter() {
    os_SetCursorPos(7, 0);
    os_PutStrLine("                                  ");
}

void getChatCursor(const vector<char>& history, int& row, int& column) {
    char lines[MAX_CHAT_LINES][CHAT_COLS];
    int total = buildChatLines(history, lines);

    int visible = total;
    if (visible > CHAT_ROWS) visible = CHAT_ROWS;
    row = visible - 1;
    if (row < 0) row = 0;

    int last_visible = total - 1;
    if (total > CHAT_ROWS) last_visible = CHAT_ROWS - 1 + (total - CHAT_ROWS);

    column = 0;
    while (column < CHAT_COLS - 1 && lines[last_visible][column] != '\0') {
        column++;
    }
}

void appendVisibleChatCharacter(char ch, int& row, int& column) {
    if (ch == '\n') {
        row++;
        column = 0;
    } else if (column >= CHAT_COLS - 1) {
        row++;
        column = 0;
    }

    if (row >= CHAT_ROWS) {
        row = CHAT_ROWS - 1;
        column = 0;
        return;
    }

    if (ch != '\n') {
        char text[2];
        text[0] = ch;
        text[1] = '\0';
        os_SetCursorPos(row, column);
        os_PutStrFull(text);
        column++;
    } else {
        os_SetCursorPos(row, 0);
    }
}

void renderChat(const vector<char>& history, int scroll) {
    char lines[MAX_CHAT_LINES][CHAT_COLS];
    int line_count = buildChatLines(history, lines);
    int max_scroll = line_count - CHAT_ROWS;
    if (max_scroll < 0) max_scroll = 0;
    if (scroll > max_scroll) scroll = max_scroll;
    if (scroll < 0) scroll = 0;

    int top = 0;
    if (line_count > CHAT_ROWS) {
        top = line_count - CHAT_ROWS - scroll;
    }

    os_ClrHome();
    for (int row = 0; row < CHAT_ROWS; ++row) {
        os_SetCursorPos(row, 0);
        if (top + row < line_count) {
            os_PutStrLine(lines[top + row]);
        }
    }

    os_SetCursorPos(7, 0);
    os_PutStrLine(scroll > 0
        ? "UP/DOWN scroll - ENTER type - CLEAR menu"
        : "ENTER type - UP/DOWN scroll - CLEAR menu");
}

bool menuSelect(int& selected,
                int& num_char,
                int& type_speed,
                int& temperature_tenths,
                RNN& rnn,
                vector<char>& vocab
                vector<char>& history) {
    const char* options[] = {
        "Start Chat",
        "Output Length",
        "Typing Speed",
        "Temperature",
        "Clear Chat",
        "Load Model"
        "Exit"
    };

    while (true) {
        os_ClrHome();
        os_SetCursorPos(0, 1);
        os_PutStrLine("SHAKE - MENU");

        for (int i = 0; i < 6; ++i) {
            os_SetCursorPos(i + 1, 1);
            os_PutStrFull(i == selected ? " > " : "   ");
            os_PutStrFull(options[i]);

            char number[16];
            if (i == 1) {
                appendNumber(number, num_char);
                os_PutStrFull(" ");
                os_PutStrFull(number);
            } else if (i == 2) {
                appendNumber(number, type_speed);
                os_PutStrFull(" ");
                os_PutStrFull(number);
                os_PutStrFull("ms");
            } else if (i == 3) {
                char temp[8];
                temp[0] = ' ';
                temp[1] = (char)('0' + temperature_tenths / 10);
                temp[2] = '.';
                temp[3] = (char)('0' + temperature_tenths % 10);
                temp[4] = '\0';
                os_PutStrFull(temp);
            }
        }

        kb_Scan();
        while (!kb_IsDown(kb_KeyUp) &&
               !kb_IsDown(kb_KeyDown) &&
               !kb_IsDown(kb_KeyEnter) &&
               !kb_IsDown(kb_KeyClear)) {
            kb_Scan();
        }

        if (kb_IsDown(kb_KeyUp)) {
            selected = (selected + 5) % 6;
            waitForKeyRelease(kb_KeyUp);
        } else if (kb_IsDown(kb_KeyDown)) {
            selected = (selected + 1) % 6;
            waitForKeyRelease(kb_KeyDown);
        } else if (kb_IsDown(kb_KeyClear)) {
            waitForKeyRelease(kb_KeyClear);
            return false;
        } else if (kb_IsDown(kb_KeyEnter)) {
            waitForKeyRelease(kb_KeyEnter);

            if (selected == 0) {
                return true;
            } else if (selected == 1) {
                if (num_char == 10) num_char = 20;
                else if (num_char == 20) num_char = 40;
                else if (num_char == 40) num_char = 80;
                else num_char = 10;
            } else if (selected == 2) {
                if (type_speed == 25) type_speed = 50;
                else if (type_speed == 50) type_speed = 100;
                else type_speed = 25;
            } else if (selected == 3) {
                if (temperature_tenths == 4) temperature_tenths = 6;
                else if (temperature_tenths == 6) temperature_tenths = 8;
                else if (temperature_tenths == 8) temperature_tenths = 10;
                else temperature_tenths = 4;
            } else if (selected == 4) {
                history = vector<char>();
            } else if (selected == 5) {
                char *var_name;
                void *vat_ptr = NULL;

                while ((var_name = ti_Detect(&vat_ptr, "RNNWIEGHTS")))
                {
                    //Set up and dynamics of the app vars
                    //Identifer RNNWIEGHTS(int for vocab size)(int for hidden size)(rest of the data can easily be read)
                    uint8_t var = ti_Open(var_name, "r");
                    int vocab_size = readParse<int>(sizeof(int), 1, var)[0];
                    int hidden_size = readParse<int>(sizeof(int), 1, var)[0];
                    char* vocab_list = readParse<char>(sizeof(char), vocab_size, var);
                    float* wxh = readParse<float>(sizeof(float), (vocab_size*hidden_size), var);
                    float* whh = readParse<float>(sizeof(float), (hidden_size*hidden_size), var);
                    float* why = readParse<float>(sizeof(float), (vocab_size*hidden_size), var);
                    float* bh = readParse<float>(sizeof(float), (hidden_size), var);
                    float* by = readParse<float>(sizeof(float), (vocab_size), var);
                    ti_Close(var);
                    rnn = RNN(vocab_size, hidden_size);
    
                    load_matrix(rnn.wxh(), wxh, hidden_size, vocab_size);
                    load_matrix(rnn.whh(), whh, hidden_size, hidden_size);
                    load_matrix(rnn.why(), why, vocab_size, hidden_size);

                    for (int i = 0; i < hidden_size; ++i) rnn.bh()[i] = bh[i];
                    for (int i = 0; i < vocab_size; ++i) rnn.by()[i] = by[i];
                    vocab = vocab(vocab.size());
                    for (int i = 0; i < vocab_size; ++i) vocab.push(vocab_list[i]);
                }
                //Model wieghts via app var. How to app var? build program to convert into app var format. Probe about how to work with them
                //Idea 1. Special Character Identifiers,size,then numbers
                //Idea 2. Diffrent App vars for diffrent parts of the modle? 
            } else if (selected==6){
                return false;
            }
        }
    }
}
template <typename T>
T* readParse(size_t size, size_t count, uint8_t var){
    T temp[count];
    ti_Read(temp, size, count, var);
    return temp;

}
int main(void){
    srandom((uint32_t)clock());
    vector<char> vocab;
    
    const int vocab_size = MODEL_VOCAB_SIZE;
    int hidden_size = 64;
    for (int i = 0; i < vocab_size; ++i) vocab.push(MODEL_VOCAB[i]);

    unordered_map<char, int> char_to_index;
    for (int i = 0; i < vocab_size; ++i) {
        char_to_index.insert(vocab[i], i);
    }

    RNN rnn = RNN(vocab_size, hidden_size);
    
    load_matrix(rnn.wxh(), MODEL_WXH, hidden_size, vocab_size);
    load_matrix(rnn.whh(), MODEL_WHH, hidden_size, hidden_size);
    load_matrix(rnn.why(), MODEL_WHY, vocab_size, hidden_size);

    for (int i = 0; i < hidden_size; ++i) rnn.bh()[i] = MODEL_BH[i];
    for (int i = 0; i < vocab_size; ++i) rnn.by()[i] = MODEL_BY[i];

    vector<char> seed;
    vector<char> output;
    vector<char> history;

    int num_char = 20;
    int type_speed = 50;
    int temperature_tenths = 8;
    int selected = 0;
    char buf[20];

    while (true) {
        if (!menuSelect(selected, num_char, type_speed, temperature_tenths, rnn, vocab, history)) {
            break;
        }

        int scroll = 0;
        while (true) {
            renderChat(history, scroll);

            kb_Scan();
            while (!kb_IsDown(kb_KeyEnter) &&
                   !kb_IsDown(kb_KeyUp) &&
                   !kb_IsDown(kb_KeyDown) &&
                   !kb_IsDown(kb_KeyClear)) {
                kb_Scan();
            }

            if (kb_IsDown(kb_KeyClear)) {
                waitForKeyRelease(kb_KeyClear);
                break;
            }

            if (kb_IsDown(kb_KeyUp)) {
                scroll++;
                waitForKeyRelease(kb_KeyUp);
                continue;
            }

            if (kb_IsDown(kb_KeyDown)) {
                scroll--;
                if (scroll < 0) scroll = 0;
                waitForKeyRelease(kb_KeyDown);
                continue;
            }

            waitForKeyRelease(kb_KeyEnter);
            clearChatFooter();
            os_SetCursorPos(7, 0);
            os_GetStringInput("YOU: ", buf, sizeof(buf));

            if (buf[0] == '\0') {
                continue;
            }

            seed = vector<char>();
            output = vector<char>();
            for (int i = 0; i < (int)sizeof(buf) && buf[i] != '\0'; ++i) {
                buf[i] = (char)tolower((unsigned char)buf[i]);
                seed.push(buf[i]);
            }

            const char* you = "YOU: ";
            for (int i = 0; you[i] != '\0'; ++i) history.push(you[i]);
            for (int i = 0; i < seed.size(); ++i) history.push(seed[i]);
            history.push('\n');

            srandom((uint32_t)clock());
            rnn.generate(seed,
                        output,
                        num_char,
                        char_to_index,
                        vocab,
                        (double)temperature_tenths / 10.0);

            const char* shake = "SHAKE: ";
            for (int i = 0; shake[i] != '\0'; ++i) history.push(shake[i]);

            renderChat(history, 0);
            int chat_row;
            int chat_column;
            getChatCursor(history, chat_row, chat_column);

            for (int i = seed.size(); i < output.size(); ++i) {
                char ch = (char)tolower((unsigned char)output[i]);
                history.push(ch);

                appendVisibleChatCharacter(ch, chat_row, chat_column);

                if (chat_row >= CHAT_ROWS - 1 && chat_column >= CHAT_COLS - 1) {
                    renderChat(history, 0);
                    getChatCursor(history, chat_row, chat_column);
                }

                scroll = 0;
                pause_ticks((clock_t)((CLOCKS_PER_SEC * type_speed) / 1000));
            }

            history.push('\n');
            scroll = 0;
        }
    }

    os_ClrHome();
    return 0;
    //For tormoorw: 1. Make the display nicer 2. Add user input 3. normalize user input 4. Display output in Cap letters.
}
