use crate::lir::LirLine;
#[derive(Default, Debug)]
pub(super) struct LineBuffer(Vec<LirLine>);
impl LineBuffer {
    pub fn with_capacity(n: usize) -> Self {
        Self(Vec::with_capacity(n))
    }
    pub fn push<T: Into<LirLine>>(&mut self, line: T) {
        self.0.push(line.into());
    }
    pub fn extend<T: Into<LirLine>, I: IntoIterator<Item = T>>(&mut self, lines: I) {
        self.0.extend(lines.into_iter().map(Into::into));
    }
    pub fn extend_from_slice(&mut self, lines: &[LirLine]) {
        self.0.extend_from_slice(lines);
    }
    pub fn into_vec(self) -> Vec<LirLine> {
        self.0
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
impl<T: Into<LirLine>> FromIterator<T> for LineBuffer {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self(iter.into_iter().map(Into::into).collect())
    }
}

impl PartialEq<Vec<LirLine>> for LineBuffer {
    fn eq(&self, rhs: &Vec<LirLine>) -> bool {
        &self.0 == rhs
    }
}
