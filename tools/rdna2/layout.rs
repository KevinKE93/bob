// Device pointers are opaque on the CPU. Compute all offsets before any
// calls into HIP, and leave even an empty array a valid aligned address.
fn layout<const N:usize>(sizes:[usize;N]) -> Option<([usize;N],usize)> {
    let mut total = 0usize;
    let mut offsets = [0;N];
    for (offset,size) in offsets.iter_mut().zip(sizes) {
        *offset = total;
        total = total.checked_add(size.max(16))?.checked_add(255)? & !255;
    }
    (total <= isize::MAX as usize).then_some((offsets,total))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_aligned_ranges() {
        let lengths = [0,12,128,255,256,257,37_111_111,0];
        let (offsets,total) = layout(lengths).unwrap();
        assert_eq!(offsets[0],0);
        for (i,start) in offsets.iter().enumerate() {
            let end = offsets.get(i+1).copied().unwrap_or(total);
            assert_eq!(start % 256,0);
            assert!(*start + lengths[i].max(16) <= end);
            assert!(end - *start - lengths[i].max(16) < 256);
        }
    }
    #[test]
    fn reject_overflow() {
        assert_eq!(layout([usize::MAX]),None);
        assert_eq!(layout([isize::MAX as usize,128]),None);
        assert_eq!(layout([1024,usize::MAX-1000]),None);
    }
}
