use crate::lir::LirLine;
#[derive(Default, Debug)]
pub(super) struct LineBuffer(Vec<LirLine>);
impl LineBuffer {
    pub fn with_capacity(n: usize) -> Self {
        Self(Vec::with_capacity(n))
    }
    pub fn push(&mut self, line: LirLine) {
        self.0.push(line);
    }
    pub fn remove(&mut self, index: usize) -> LirLine {
        self.0.remove(index)
    }
    pub fn extend<I: IntoIterator<Item = LirLine>>(&mut self, lines: I) {
        self.0.extend(lines);
    }
    pub fn extend_from_slice(&mut self, lines: &[LirLine]) {
        self.0.extend_from_slice(lines);
    }
    pub fn into_vec(self) -> Vec<LirLine> {
        self.0
    }
    #[cfg(test)]
    pub fn join(&self, sep: &str) -> String {
        self.0
            .iter()
            .map(|l| l.render_zilog())
            .collect::<Vec<_>>()
            .join(sep)
    }
}
impl std::ops::Deref for LineBuffer {
    type Target = [LirLine];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl From<Vec<LirLine>> for LineBuffer {
    fn from(v: Vec<LirLine>) -> Self {
        Self(v)
    }
}
impl FromIterator<LirLine> for LineBuffer {
    fn from_iter<I: IntoIterator<Item = LirLine>>(iter: I) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl PartialEq<Vec<LirLine>> for LineBuffer {
    fn eq(&self, rhs: &Vec<LirLine>) -> bool {
        &self.0 == rhs
    }
}
