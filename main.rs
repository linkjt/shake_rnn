use ndarray::{Array, Array1, Array2, Axis, Dimension, Ix1, Ix2};
use rand::{rngs::StdRng, SeedableRng};
use rand_distr::{WeightedIndex, Distribution, StandardNormal};
use std::collections::HashMap;
use std::fs;

fn main() {
    let contents = fs::read_to_string("shakespeare.txt")
        .expect("Should have been able to read the file")
        .to_lowercase();

    let mut letters: HashMap<char, usize> = HashMap::new();
    for ch in contents.chars() {
        if !letters.contains_key(&ch) {
            let index = letters.len();
            letters.insert(ch, index);
        }
    }

    // 1. Define vocab_size FIRST, before creating idx_to_char
    let vocab_size = letters.len();
    let mut idx_to_char = vec![' '; vocab_size];
    for (&ch, &idx) in &letters {
        idx_to_char[idx] = ch;
    }

    // 2. Slice the text to a manageable size (e.g., 50,000 characters)
    let train_text: String = contents.chars().take(200000).collect();

    // 3. Pre-allocate ALL one-hot vectors and target indices ONCE
    let all_inputs: Vec<Array1<f64>> = create_inputs(&train_text, &letters, vocab_size);
    let all_targets: Vec<usize> = train_text.chars().map(|ch| letters[&ch]).collect();

    let mut rnn = RNN::new(vocab_size, 64);
    let seq_len = 32;
    let mut learn_rate = .002;
    // 4. Restore the outer epoch loop and metric trackers
    for epoch in 0..=500 {
        let mut loss = 0.0;
        let mut num_correct = 0;
        let mut total = 0;
        rnn.last_hs.clear();
        let mut h = Array1::<f64>::zeros(hidden_size);
        let mut dys: Vec<Array1<f64>> = Vec::new();
        

        
            
        for i in (0..(all_inputs.len() - seq_len)).step_by(seq_len) {
            
            let inputs = &all_inputs[i..i + seq_len];
            let targets = &all_targets[i + 1..i + 1 + seq_len];

            // 1. Run the ENTIRE 32-char chunk at once (passing h in, getting updated h back)
            let (outs, next_h) = rnn.forward(inputs, h);
            h = next_h;

            // 2. Collect the 32 output gradients for this chunk
            dys.clear();
            for (t, out) in outs.iter().enumerate() {
                let probs = softmax(out.as_slice().expect("Output should be contiguous"));
                loss -= probs[targets[t]].max(1e-12).ln();

                let pred = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(idx, _)| idx)
                    .unwrap();
                if pred == targets[t] {
                    num_correct += 1;
                }
                total += 1;

                let mut dl_dy = Array1::from_vec(probs);
                dl_dy[targets[t]] -= 1.0;
                dys.push(dl_dy);
            }

    // 3. Backprop all 32 steps together
            rnn.backprop(inputs, &dys, learn_rate);
        }

            //Currently not corrected logic for predicitng single value
        let train_loss = loss / total as f64;
        let train_acc = num_correct as f64 / total as f64;
        println!("Epoch: {epoch} | Loss: {train_loss:.4} | Accuracy: {train_acc:.4}");

        let sample = rnn.generate("romeo: ", 150, &letters, &idx_to_char, 0.8);
        println!("Sample:\n{sample}\n---");
    }
}

fn create_inputs(
    contents: &str,
    letters: &HashMap<char, usize>,
    vocab_size: usize,
) -> Vec<Array1<f64>> {
    contents
        .chars()
        .map(|ch| {
            let mut one_hot = Array1::<f64>::zeros(vocab_size);
            one_hot[letters[&ch]] = 1.0;
            one_hot
        })
        .collect()
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp_logits: Vec<f64> = logits
        .iter()
        .map(|&logit| (logit - max_logit).exp())
        .collect();
    let sum_exp: f64 = exp_logits.iter().sum();
    exp_logits.iter().map(|&x| x / sum_exp).collect()
}

struct RNN {
    wxh: Array2<f64>,
    wxh_adam: AdamParam<Ix2>,
    whh: Array2<f64>,
    whh_adam: AdamParam<Ix2>,
    why: Array2<f64>,
    why_adam: AdamParam<Ix2>,
    bh: Array1<f64>,
    bh_adam: AdamParam<Ix1>,
    by: Array1<f64>,
    by_adam: AdamParam<Ix1>,
    last_hs: Vec<Array1<f64>>,
    t: i32,
}

impl RNN {
    fn new(vocab_size: usize, hidden_size: usize) -> Self {
        let mut rng = StdRng::seed_from_u64(0);
        let mut random_array = |rows: usize, cols: usize| {
            Array2::from_shape_fn((rows, cols), |_| {
                let value: f64 = StandardNormal.sample(&mut rng);
                value / (cols as f64).sqrt()
            })
        };


        Self {
            wxh: random_array(hidden_size, vocab_size),
            wxh_adam: AdamParam::zeros((hidden_size, vocab_size).into_dimension()),
            whh: random_array(hidden_size, hidden_size),
            whh_adam: AdamParam::zeros((hidden_size, hidden_size).into_dimension()),
            why: random_array(vocab_size, hidden_size),
            why_adam: AdamParam::zeros((vocab_size, hidden_size).into_dimension()),
            bh: Array1::zeros(hidden_size),
            bh_adam: AdamParam::zeros(hidden_size.into_dimension()),
            by: Array1::zeros(vocab_size),
            by_adam: AdamParam::zeros(vocab_size.into_dimension()),
            last_hs: Vec::new(),
            t: 0,
        }
    }

    fn forward(&mut self, inputs: &[Array1<f64>], mut h: Array1<f64>) -> (Vec<Array1<f64>>, Array1<f64>) {
        let mut y_list = Vec::with_capacity(inputs.len());
        self.last_hs.clear();
        self.last_hs.push(h.clone());

        for x in inputs {
            let mut next_h = self.wxh.dot(x) + self.whh.dot(&h) + &self.bh;
            next_h.mapv_inplace(f64::tanh);
            h = next_h;

            let y = self.why.dot(&h) + &self.by;
            y_list.push(y);
            self.last_hs.push(h.clone());
        }

        (y_list, h)
}


    fn backprop(&mut self, inputs: &[Array1<f64>], dy: Vec<Array1<f64>>, learn_rate: f64) {
        let n = inputs.len();

        let mut dwhy = Array2::<f64>::zeros(self.why.raw_dim());
        let mut dby = Array1::<f64>::zeros(self.by.raw_dim());

        let mut dwhh = Array2::<f64>::zeros(self.whh.raw_dim());
        let mut dwxh = Array2::<f64>::zeros(self.wxh.raw_dim());
        let mut dbh = Array1::<f64>::zeros(self.bh.raw_dim());

        let mut dh_next = Array1::<f64>::zeros(self.whh.nrows());

        for t in (0..n).rev() {
            
            let dy = &dys[t];
            let h_curr = &self.last_hs[t + 1];
            dwhy+=&(&dy.view().insert_axis(Axis(1))) * &h_curr.view().insert_axis(Axis(0));
            
            dby+=dy;
            
            let dh = self.why.t().dot(dy) + &dh_next;
            let temp = (1.0 - (h_curr * h_curr)) * &dh;

            dbh += &temp;
            dwhh += &(&temp.view().insert_axis(Axis(1))
                * &self.last_hs[t].view().insert_axis(Axis(0)));
            dwxh += &(&temp.view().insert_axis(Axis(1))
                * &inputs[t].view().insert_axis(Axis(0)));

            dh_next = self.whh.t().dot(&temp);
            
            
        }

        for g in [&mut dwhy, &mut dwhh, &mut dwxh] {
            g.mapv_inplace(|x| x.clamp(-1.0, 1.0));
        }
        for g in [&mut dbh, &mut dby] {
            g.mapv_inplace(|x| x.clamp(-1.0, 1.0));
        }
        self.t+=1;
        self.wxh_adam.step(&wxh,dwxh,learn_rate,self.t);
        self.whh_adam.step(&whh,dwhh,learn_rate,self.t);
        self.why_adam.step(&why,dwhy,learn_rate,self.t);
        self.bh_adam.step(&bh,dbh,learn_rate,self.t);
        self.by_adam.step(&by,dby,learn_rate,self.t);
        
        
    }
    fn generate(
        &self,
        seed: &str,
        length: usize,
        letters: &HashMap<char, usize>,
        idx_to_char: &[char],
        temperature: f64,
    ) -> String {
        let vocab_size = idx_to_char.len();
        let hidden_size = self.whh.nrows();
        let mut h = Array1::<f64>::zeros(hidden_size);
        let mut rng = rand::thread_rng();

        let mut output = String::from(seed);
        let mut last_y = Array1::<f64>::zeros(vocab_size);

        // 1. Warm up hidden state with the seed prompt
        for ch in seed.to_lowercase().chars() {
            if let Some(&idx) = letters.get(&ch) {
                let mut x = Array1::<f64>::zeros(vocab_size);
                x[idx] = 1.0;

                h = self.wxh.dot(&x) + self.whh.dot(&h) + &self.bh;
                h.mapv_inplace(f64::tanh);
                last_y = self.why.dot(&h) + &self.by;
            }
        }

        // 2. Generate new characters one by one
        for _ in 0..length {
            let scaled_logits: Vec<f64> = last_y.iter().map(|&v| v / temperature).collect();
            let probs = softmax(&scaled_logits);

            // Sample from probability distribution
            let dist = WeightedIndex::new(&probs).unwrap();
            let next_idx = dist.sample(&mut rng);
            let next_char = idx_to_char[next_idx];
            output.push(next_char);

            // Feed predicted character into the next step
            let mut x = Array1::<f64>::zeros(vocab_size);
            x[next_idx] = 1.0;
            h = self.wxh.dot(&x) + self.whh.dot(&h) + &self.bh;
            h.mapv_inplace(f64::tanh);
            last_y = self.why.dot(&h) + &self.by;
        }

        output
    }
}
struct AdamParam<D: Dimension>{
    m: Array<f64, D>,
    v: Array<f64, D>,
}
impl<D: Dimension> AdamParam<D>{
    fn zeros(dim: D) -> Self{
        Self{
            m: Array::zeros(dim.clone()),
            v: Array::zeros(dim),
        }
    }
    fn step(&mut self, param: &mut Array<f64, D>, grad: &Array<f64, D>, lr: f64, t:i32){
        let beta1 = .9;
        let beta2 = .999;
        let eps = 1e-8;

        self.m = beta1 * &self.m + (1.0-beta1)*grad;
        self.v = beta2 * &self.v + (1.0-beta2)*(grad*grad)
        let m_hat = &self.m/(1.0-beta1.powi(t));
        let v_hat = &self.v/(1.0-beta2.powi(t));
        *param -= &(lr * &m_hat/(v_hat.mapv(f64::sqrt)+eps));
    }
}