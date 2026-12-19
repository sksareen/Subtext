//! Bounded sample queue between an OS audio callback thread and the pipeline thread.
//!
//! The producer never blocks on the consumer: when the queue is full the oldest
//! samples are dropped and counted, so a stalled pipeline can't stall the OS audio thread.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

struct Inner {
    q: VecDeque<f32>,
    closed: bool,
    dropped: u64,
}

struct Shared {
    inner: Mutex<Inner>,
    cv: Condvar,
    capacity: usize,
}

#[derive(Clone)]
pub struct RingProducer(Arc<Shared>);
pub struct RingConsumer(Arc<Shared>);

pub fn ring(capacity: usize) -> (RingProducer, RingConsumer) {
    let s = Arc::new(Shared {
        inner: Mutex::new(Inner {
            q: VecDeque::with_capacity(capacity),
            closed: false,
            dropped: 0,
        }),
        cv: Condvar::new(),
        capacity,
    });
    (RingProducer(s.clone()), RingConsumer(s))
}

impl RingProducer {
    pub fn push(&self, samples: &[f32]) {
        let mut g = self.0.inner.lock().unwrap();
        g.q.extend(samples.iter().copied());
        if g.q.len() > self.0.capacity {
            let over = g.q.len() - self.0.capacity;
            g.q.drain(..over);
            g.dropped += over as u64;
        }
        drop(g);
        self.0.cv.notify_one();
    }

    /// Marks the stream finished; the consumer drains what is left, then sees the end.
    pub fn close(&self) {
        self.0.inner.lock().unwrap().closed = true;
        self.0.cv.notify_all();
    }
}

impl Drop for RingConsumer {
    fn drop(&mut self) {
        self.0.inner.lock().unwrap().closed = true;
    }
}

impl RingConsumer {
    /// Blocks until at least `min` samples are queued (or the stream is closed),
    /// then returns up to `max`. `None` when closed and empty.
    pub fn pop(&self, min: usize, max: usize) -> Option<Vec<f32>> {
        let mut g = self.0.inner.lock().unwrap();
        loop {
            if g.q.len() >= min.max(1) || (g.closed && !g.q.is_empty()) {
                let n = g.q.len().min(max);
                return Some(g.q.drain(..n).collect());
            }
            if g.closed {
                return None;
            }
            g = self.0.cv.wait_timeout(g, Duration::from_millis(200)).unwrap().0;
        }
    }

    /// Samples discarded because the consumer fell behind.
    pub fn dropped(&self) -> u64 {
        self.0.inner.lock().unwrap().dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_oldest_when_full() {
        let (p, c) = ring(4);
        p.push(&[1.0, 2.0, 3.0]);
        p.push(&[4.0, 5.0, 6.0]);
        assert_eq!(c.dropped(), 2);
        assert_eq!(c.pop(1, 10).unwrap(), vec![3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn close_drains_then_ends() {
        let (p, c) = ring(16);
        p.push(&[1.0]);
        p.close();
        assert_eq!(c.pop(100, 100).unwrap(), vec![1.0]);
        assert!(c.pop(1, 10).is_none());
    }

    #[test]
    fn blocks_until_data_from_another_thread() {
        let (p, c) = ring(16);
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            p.push(&[0.5; 3]);
        });
        assert_eq!(c.pop(3, 3).unwrap().len(), 3);
        t.join().unwrap();
    }
}
