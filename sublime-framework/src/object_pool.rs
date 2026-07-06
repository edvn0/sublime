use std::marker::PhantomData;

pub struct Handle<Tag> {
    index: u32,
    generation: u32,
    _marker: PhantomData<fn() -> Tag>,
}

impl<Tag> Clone for Handle<Tag> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Tag> Copy for Handle<Tag> {}

impl<Tag> PartialEq for Handle<Tag> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}
impl<Tag> Eq for Handle<Tag> {}

impl<Tag> std::hash::Hash for Handle<Tag> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<Tag> std::fmt::Debug for Handle<Tag> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Handle")
            .field("index", &self.index)
            .field("generation", &self.generation)
            .finish()
    }
}

impl<Tag> Handle<Tag> {
    fn new(index: u32, generation: u32) -> Self {
        Self {
            index,
            generation,
            _marker: PhantomData,
        }
    }

    /// The pool slot index this handle refers to — used directly as the
    /// bindless descriptor array index for the binding backed by this pool.
    pub fn index(&self) -> u32 {
        self.index
    }
}

enum Slot<T> {
    Occupied {
        generation: u32,
        value: T,
    },
    Free {
        generation: u32,
        next_free: Option<u32>,
    },
}

/// `Tag` defaults to `T`, so existing single-pool-per-type call sites
/// (`Pool<i32>`, `Pool<String>`, etc.) keep compiling unchanged. Pass an
/// explicit marker type when multiple pools share the same `T` and must
/// remain mutually incompatible at the handle level (e.g. ImageView vs.
/// StorageImageView, both backed by `vk::ImageView`).
pub struct Pool<T, Tag = T> {
    slots: Vec<Slot<T>>,
    free_head: Option<u32>,
    live_count: usize,
    _tag: PhantomData<fn() -> Tag>,
}

impl<T, Tag> Pool<T, Tag> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: None,
            live_count: 0,
            _tag: PhantomData,
        }
    }

    pub fn insert(&mut self, value: T) -> Handle<Tag> {
        self.live_count += 1;

        match self.free_head {
            Some(index) => {
                let Slot::Free {
                    generation,
                    next_free,
                } = self.slots[index as usize]
                else {
                    unreachable!("free_head pointed at occupied slot");
                };
                self.free_head = next_free;
                self.slots[index as usize] = Slot::Occupied { generation, value };
                Handle::new(index, generation)
            }
            None => {
                let index = self.slots.len() as u32;
                self.slots.push(Slot::Occupied {
                    generation: 0,
                    value,
                });
                Handle::new(index, 0)
            }
        }
    }

    pub fn remove(&mut self, handle: Handle<Tag>) -> Option<T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        match slot {
            Slot::Occupied { generation, .. } if *generation == handle.generation => {
                let next_gen = generation.wrapping_add(1);
                let Slot::Occupied { value, .. } = std::mem::replace(
                    slot,
                    Slot::Free {
                        generation: next_gen,
                        next_free: self.free_head,
                    },
                ) else {
                    unreachable!()
                };
                self.free_head = Some(handle.index);
                self.live_count -= 1;
                Some(value)
            }
            _ => None, // stale generation or already-free — caller should log a double-free
        }
    }

    pub fn get(&self, handle: Handle<Tag>) -> Option<&T> {
        match self.slots.get(handle.index as usize)? {
            Slot::Occupied { generation, value } if *generation == handle.generation => Some(value),
            _ => None,
        }
    }

    pub fn iter_live(&self) -> impl Iterator<Item = (Handle<Tag>, &T)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| match slot {
                Slot::Occupied { generation, value } => {
                    Some((Handle::new(i as u32, *generation), value))
                }
                Slot::Free { .. } => None,
            })
    }

    pub fn live_count(&self) -> usize {
        self.live_count
    }
}

impl<T, Tag> Default for Pool<T, Tag> {
    fn default() -> Self {
        Self::new()
    }
}
