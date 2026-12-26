#include <cmath>
#include <cstddef>
#include <cstdint>
#include "unordered_map.h"
#include <utility>
#include "vector.h"
#include <ti/screen.h>
#include <sys/util.h>
#include <fileioc.h>
#include <keypadc.h>
#include <cctype>
#include <time.h>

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

    void clear(){
        wxh_.clear();
        whh_.clear();
        why_.clear();
        bh_.clear();
        by_.clear();
    }

    void generate(
        const vector<char>& seed,
        vector<char>& output,
        int characters_to_generate,
        const unordered_map<char, int>& char_to_index,
        const vector<char>& index_to_char,
        double temperature,
        void (*progress)(int, int)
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
            const double random_num = (double)rand() / ((double)RAND_MAX + 1.0);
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
            if (progress != nullptr) {
                progress(n + 1, characters_to_generate);
            }
        }

        return;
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

const char MODEL_TAG[] = "RNNWEIGHTS";
const int MAX_MODEL_DIMENSION = 128;

struct ModelName {
    char value[10];
};

bool readModelMatrix(Matrix& matrix, int rows, int columns, uint8_t var) {
    float row[MAX_MODEL_DIMENSION];
    for (int row_index = 0; row_index < rows; ++row_index) {
        if (ti_Read(row, sizeof(float), columns, var) != (size_t)columns) {
            return false;
        }
        for (int column = 0; column < columns; ++column) {
            matrix[row_index][column] = row[column];
        }
    }
    return true;
}

bool loadModel(const char* name,
               RNN& rnn,
               vector<char>& vocab,
               unordered_map<char, int>& char_to_index) {
    uint8_t var = ti_Open(name, "r");
    if (var == 0) {
        return false;
    }

    char tag[sizeof(MODEL_TAG) - 1];
    std::uint32_t vocab_size_raw = 0;
    std::uint32_t hidden_size_raw = 0;
    bool valid = ti_Read(tag, sizeof(char), sizeof(tag), var) == sizeof(tag);
    for (int i = 0; valid && i < (int)sizeof(tag); ++i) {
        valid = tag[i] == MODEL_TAG[i];
    }
    valid = valid && ti_Read(&vocab_size_raw, sizeof(vocab_size_raw), 1, var) == 1;
    valid = valid && ti_Read(&hidden_size_raw, sizeof(hidden_size_raw), 1, var) == 1;
    if (!valid || vocab_size_raw == 0 || hidden_size_raw == 0 ||
        vocab_size_raw > MAX_MODEL_DIMENSION || hidden_size_raw > MAX_MODEL_DIMENSION) {
        ti_Close(var);
        return false;
    }

    const int vocab_size = static_cast<int>(vocab_size_raw);
    const int hidden_size = static_cast<int>(hidden_size_raw);

    const size_t matrix_values = (size_t)hidden_size * vocab_size +
                                 (size_t)hidden_size * hidden_size +
                                 (size_t)vocab_size * hidden_size;
    const size_t vector_values = (size_t)hidden_size + vocab_size;
    const size_t expected_size = sizeof(tag) + 2 * sizeof(std::uint32_t) +
                                 (size_t)vocab_size +
                                 sizeof(float) * (matrix_values + vector_values);
    if (ti_GetSize(var) < expected_size) {
        ti_Close(var);
        return false;
    }
    rnn.clear();
    

    char model_vocab[MAX_MODEL_DIMENSION];
    valid = ti_Read(model_vocab, sizeof(char), vocab_size, var) == (size_t)vocab_size;
    RNN loaded(vocab_size, hidden_size);
    valid = valid && readModelMatrix(loaded.wxh(), hidden_size, vocab_size, var);
    valid = valid && readModelMatrix(loaded.whh(), hidden_size, hidden_size, var);
    valid = valid && readModelMatrix(loaded.why(), vocab_size, hidden_size, var);

    float values[MAX_MODEL_DIMENSION];
    if (valid) {
        valid = ti_Read(values, sizeof(float), hidden_size, var) == (size_t)hidden_size;
        for (int i = 0; valid && i < hidden_size; ++i) loaded.bh()[i] = values[i];
    }
    if (valid) {
        valid = ti_Read(values, sizeof(float), vocab_size, var) == (size_t)vocab_size;
        for (int i = 0; valid && i < vocab_size; ++i) loaded.by()[i] = values[i];
    }
    ti_Close(var);
    if (!valid) {
        return false;
    }

    vector<char> loaded_vocab;
    for (int i = 0; i < vocab_size; ++i) loaded_vocab.push(model_vocab[i]);
    rnn = std::move(loaded);
    vocab = std::move(loaded_vocab);
    char_to_index.clear();
    for (int i = 0; i < vocab_size; ++i) {
        char_to_index.insert(vocab[i], i);
    }
    return true;
}

void listModels(vector<ModelName>& models) {
    void* search_position = NULL;
    char* name;
    while ((name = ti_Detect(&search_position, MODEL_TAG))) {
        ModelName model = {};
        int i = 0;
        while (i < 9 && name[i] != '\0') {
            model.value[i] = name[i];
            ++i;
        }
        model.value[i] = '\0';
        models.push(model);
    }
}

int pickModel(const vector<ModelName>& models) {
    const int count = models.size();
    if (count == 0) {
        os_ClrHome();
        os_SetCursorPos(2, 0);
        os_PutStrLine("No models found");
        os_SetCursorPos(7, 0);
        os_PutStrLine("CLEAR to return");
        while (true) {
            kb_Scan();
            if (kb_IsDown(kb_KeyClear)) {
                waitForKeyRelease(kb_KeyClear);
                return -1;
            }
        }
    }

    int selected = 0;
    while (true) {
        os_ClrHome();
        os_SetCursorPos(0, 0);
        os_PutStrLine("SELECT MODEL");
        int first = selected > 5 ? selected - 5 : 0;
        for (int row = 0; row < 6 && first + row < count; ++row) {
            os_SetCursorPos(row + 1, 0);
            os_PutStrFull(first + row == selected ? "> " : "  ");
            os_PutStrFull(models[first + row].value);
        }
        os_SetCursorPos(7, 0);
        os_PutStrLine("UP/DN choose ENTER load");

        kb_Scan();
        while (!kb_IsDown(kb_KeyUp) && !kb_IsDown(kb_KeyDown) &&
               !kb_IsDown(kb_KeyEnter) && !kb_IsDown(kb_KeyClear)) {
            kb_Scan();
        }
        if (kb_IsDown(kb_KeyClear)) {
            waitForKeyRelease(kb_KeyClear);
            return -1;
        }
        if (kb_IsDown(kb_KeyUp)) {
            selected = (selected + count - 1) % count;
            waitForKeyRelease(kb_KeyUp);
        } else if (kb_IsDown(kb_KeyDown)) {
            selected = (selected + 1) % count;
            waitForKeyRelease(kb_KeyDown);
        } else {
            waitForKeyRelease(kb_KeyEnter);
            return selected;
        }
    }
}

void showGenerationProgress(int completed, int total) {
    char count[12];
    os_SetCursorPos(7, 0);
    os_PutStrLine("                        ");
    os_SetCursorPos(7, 0);
    os_PutStrFull("Generating ");
    appendNumber(count, completed);
    os_PutStrFull(count);
    os_PutStrFull("/");
    appendNumber(count, total);
    os_PutStrFull(count);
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
                bool& model_loaded,
                vector<char>& vocab,
                unordered_map<char, int>& char_to_index,
                vector<char>& history) {
    const char* options[] = {
        "Start Chat",
        "Output Length",
        "Typing Speed",
        "Temperature",
        "Clear Chat",
        "Load Model",
        "Exit"
    };

    while (true) {
        os_ClrHome();
        os_SetCursorPos(0, 1);
        os_PutStrLine("SHAKE - MENU");

        for (int i = 0; i < 7; ++i) {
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
            selected = (selected + 6) % 7;
            waitForKeyRelease(kb_KeyUp);
        } else if (kb_IsDown(kb_KeyDown)) {
            selected = (selected + 1) % 7;
            waitForKeyRelease(kb_KeyDown);
        } else if (kb_IsDown(kb_KeyClear)) {
            waitForKeyRelease(kb_KeyClear);
            return false;
        } else if (kb_IsDown(kb_KeyEnter)) {
            waitForKeyRelease(kb_KeyEnter);

            if (selected == 0) {
                if (model_loaded) {
                    return true;
                }
                os_ClrHome();
                os_SetCursorPos(2, 0);
                os_PutStrLine("Load a model first");
                os_SetCursorPos(7, 0);
                os_PutStrLine("ENTER to continue");
                while (true) {
                    kb_Scan();
                    if (kb_IsDown(kb_KeyEnter)) {
                        waitForKeyRelease(kb_KeyEnter);
                        break;
                    }
                }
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
                vector<ModelName> models;
                listModels(models);
                int choice = pickModel(models);
                if (choice >= 0) {
                    if (loadModel(models[choice].value, rnn, vocab, char_to_index)) {
                        model_loaded = true;
                        history = vector<char>();
                    } else {
                        model_loaded = false;
                        os_ClrHome();
                        os_SetCursorPos(2, 0);
                        os_PutStrLine("Model could not load");
                        os_SetCursorPos(7, 0);
                        os_PutStrLine("ENTER to continue");
                        while (true) {
                            kb_Scan();
                            if (kb_IsDown(kb_KeyEnter)) {
                                waitForKeyRelease(kb_KeyEnter);
                                break;
                            }
                        }
                    }
                }
            } else if (selected == 6) {
                return false;
            }
        }
    }
}
int main(void){
    srandom((uint32_t)clock());
    vector<char> vocab;
    unordered_map<char, int> char_to_index;
    RNN rnn(1, 1);
    bool model_loaded = false;

    vector<char> seed;
    vector<char> output;
    vector<char> history;

    int num_char = 20;
    int type_speed = 50;
    int temperature_tenths = 8;
    int selected = 0;
    char buf[20];

    while (true) {
        if (!menuSelect(selected, num_char, type_speed, temperature_tenths,
                rnn, model_loaded, vocab, char_to_index, history)) {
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

            bool supported_seed = true;
            for (int i = 0; i < seed.size(); ++i) {
                if (!char_to_index.find(seed[i])) {
                    supported_seed = false;
                    break;
                }
            }
            if (!supported_seed) {
                os_ClrHome();
                os_SetCursorPos(2, 0);
                os_PutStrLine("Unsupported character");
                os_SetCursorPos(7, 0);
                os_PutStrLine("ENTER to continue");
                while (true) {
                    kb_Scan();
                    if (kb_IsDown(kb_KeyEnter)) {
                        waitForKeyRelease(kb_KeyEnter);
                        break;
                    }
                }
                continue;
            }

            const char* you = "YOU: ";
            for (int i = 0; you[i] != '\0'; ++i) history.push(you[i]);
            for (int i = 0; i < seed.size(); ++i) history.push(seed[i]);
            history.push('\n');

            srandom((uint32_t)clock());
            renderChat(history, 0);
            rnn.generate(seed,
                        output,
                        num_char,
                        char_to_index,
                        vocab,
                        (double)temperature_tenths / 10.0,
                        showGenerationProgress);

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
}
//AI used: Menu formating, APP var headers and correcting ossies, figureing out issue with rand vs random