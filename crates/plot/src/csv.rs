//! Reading the small CSV files the experiments write.
//!
//! The files are written by this project, so the format is narrow on
//! purpose: a header row, commas between cells, no quoting, no commas inside
//! a cell. Anything else is an error, not a guess.

/// One CSV file: the column names and every row as raw text cells.
pub struct Table {
    header: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl Table {
    /// Parses the whole file. Blank lines are skipped; Windows line ends are
    /// accepted. Every row must have as many cells as the header.
    pub fn parse(text: &str) -> Result<Table, String> {
        let mut lines = text.lines().map(str::trim_end).filter(|l| !l.is_empty());
        let header: Vec<String> = match lines.next() {
            Some(line) => split(line),
            None => return Err("empty file: no header row".to_string()),
        };
        let mut rows = Vec::new();
        for (i, line) in lines.enumerate() {
            let cells = split(line);
            if cells.len() != header.len() {
                return Err(format!(
                    "row {}: {} cells, but the header has {}",
                    i + 2,
                    cells.len(),
                    header.len()
                ));
            }
            rows.push(cells);
        }
        Ok(Table { header, rows })
    }

    /// Number of data rows, header not counted.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    fn column(&self, name: &str) -> Result<usize, String> {
        match self.header.iter().position(|h| h == name) {
            Some(i) => Ok(i),
            None => Err(format!("no column `{name}`")),
        }
    }

    /// The cell as text, exactly as written.
    pub fn text(&self, row: usize, name: &str) -> Result<&str, String> {
        let col = self.column(name)?;
        Ok(&self.rows[row][col])
    }

    /// The cell as a number. An empty cell means "no value" and gives
    /// `None`: in `nucleus.csv` the last bin has no upper end. A cell that
    /// is neither empty nor a number is an error, so a typo cannot turn
    /// into a silent zero.
    pub fn number(&self, row: usize, name: &str) -> Result<Option<f64>, String> {
        let cell = self.text(row, name)?;
        if cell.is_empty() {
            return Ok(None);
        }
        match cell.parse::<f64>() {
            Ok(v) => Ok(Some(v)),
            Err(_) => Err(format!(
                "row {}, column `{name}`: `{cell}` is not a number",
                row + 2
            )),
        }
    }

    /// Like [`Table::number`], but an empty cell is an error too.
    pub fn required(&self, row: usize, name: &str) -> Result<f64, String> {
        match self.number(row, name)? {
            Some(v) => Ok(v),
            None => Err(format!("row {}, column `{name}` is empty", row + 2)),
        }
    }
}

fn split(line: &str) -> Vec<String> {
    let mut cells = Vec::new();
    for cell in line.split(',') {
        cells.push(cell.trim().to_string());
    }
    cells
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_header_and_rows() {
        let t = Table::parse("step,val\n0,7.05\n250,4.8\n").unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!(t.required(1, "step").unwrap(), 250.0);
        assert_eq!(t.required(1, "val").unwrap(), 4.8);
    }

    #[test]
    fn accepts_windows_line_ends_and_blank_lines() {
        let t = Table::parse("a,b\r\n1,2\r\n\r\n3,4\r\n").unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!(t.required(1, "b").unwrap(), 4.0);
    }

    #[test]
    fn an_empty_cell_is_no_value_not_zero() {
        let t = Table::parse("from,to,positions\n1025,,0\n").unwrap();
        assert_eq!(t.number(0, "to").unwrap(), None);
        assert!(t.required(0, "to").is_err());
        assert_eq!(t.number(0, "positions").unwrap(), Some(0.0));
    }

    #[test]
    fn text_where_a_number_is_asked_for_is_an_error() {
        let t = Table::parse("sampler,share\nreal text,0.05\n").unwrap();
        assert_eq!(t.text(0, "sampler").unwrap(), "real text");
        assert!(t.number(0, "sampler").is_err());
    }

    #[test]
    fn ragged_rows_and_missing_columns_are_errors() {
        assert!(Table::parse("a,b\n1,2,3\n").is_err());
        assert!(Table::parse("").is_err());
        let t = Table::parse("a\n1\n").unwrap();
        assert!(t.text(0, "b").is_err());
    }
}
